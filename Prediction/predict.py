"""
Diabetes project - prediction tool (Bonus 2: saving and reusing trained models).

Loads the 4 saved models + preprocessing objects from ../Models (NO retraining)
and predicts for new patients.

Usage
-----
  python predict.py                      # type the values of one patient interactively
  python predict.py --file patients.csv  # predict for every row of a CSV file
  python predict.py --demo               # run on 3 built-in example patients

Required columns / inputs:
  Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI,
  DiabetesPedigreeFunction, Age
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "Models"
MODEL_FILES = {
    "p1_lecture": "problem1_lecture.joblib",      # Linear Regression  -> Glucose
    "p1_selfstudy": "problem1_selfstudy.joblib",  # Random Forest Reg. -> Glucose
    "p2_lecture": "problem2_lecture.joblib",      # Logistic Regression -> Outcome
    "p2_selfstudy": "problem2_selfstudy.joblib",  # Random Forest Clf.  -> Outcome
}
REQUIRED = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
            "DiabetesPedigreeFunction", "Age"]


def load_artifacts(models_dir=MODELS_DIR):
    """Load the saved models and preprocessing objects."""
    models_dir = Path(models_dir)
    missing = [f for f in list(MODEL_FILES.values()) + ["preprocessors.joblib"] if not (models_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing model files in {models_dir}: {missing}. Run the notebook first.")
    models = {k: joblib.load(models_dir / f) for k, f in MODEL_FILES.items()}
    prep = joblib.load(models_dir / "preprocessors.joblib")
    return models, prep


def clean(raw, prep):
    """Apply the SAME cleaning rules learned in the notebook (no refitting).
    Returns the cleaned frame and a log of what was changed."""
    d = raw.copy()
    log = []
    d.columns = [c.strip() for c in d.columns]
    drop = [c for c in ["PatientID", "Hospital"] if c in d.columns]
    if drop:
        d = d.drop(columns=drop)
        log.append(f"Dropped irrelevant columns: {drop}")
    if "Outcome" in d.columns:
        mapped = d["Outcome"].astype(str).str.strip().str.lower().map(prep["outcome_map"])
        log.append(f"Standardized Outcome labels ({d['Outcome'].nunique()} -> {mapped.nunique()} values)")
        d["Outcome"] = mapped
    n_before = len(d)
    for col in prep["raw_columns"]:
        text = d[col].astype(str).str.replace(",", ".", regex=False)
        d[col] = pd.to_numeric(text.str.extract(r"(-?\d+\.?\d*)")[0], errors="coerce")
    d = d.drop_duplicates()
    if len(d) < n_before:
        log.append(f"Removed {n_before - len(d)} duplicate rows")
    for col in prep["raw_columns"]:
        lo, hi = prep["valid_ranges"][col]
        bad = d[col].notna() & ((d[col] < lo) | (d[col] > hi))
        if bad.any():
            log.append(f"{col}: {int(bad.sum())} invalid values (outside {lo}-{hi}) set to missing")
        d.loc[bad, col] = np.nan
        if col in prep["caps"]:
            lo_c, hi_c = prep["caps"][col]
            n_cap = int(((d[col] < lo_c) | (d[col] > hi_c)).sum())
            if n_cap:
                log.append(f"{col}: {n_cap} outliers capped to [{lo_c:.2f}, {hi_c:.2f}]")
            d[col] = d[col].clip(lo_c, hi_c)
        n_na = int(d[col].isna().sum())
        if n_na:
            log.append(f"{col}: {n_na} missing values filled with training median {prep['medians'][col]:.2f}")
        d[col] = d[col].fillna(prep["medians"][col])
    if "Outcome" in d.columns:
        d = d[d["Outcome"].notna()].copy()
        d["Outcome"] = d["Outcome"].astype(int)
    if not log:
        log.append("No problems found: data was already clean")
    return d, log


def transform(d, prep):
    """Create the model features (log transforms + one-hot BMI categories)."""
    d = d.copy()
    for col in prep["log_cols"]:
        d[f"{col}_log"] = np.log1p(d[col])
    cat = pd.cut(d["BMI"], bins=prep["bmi_bins"], labels=prep["bmi_labels"], right=False)
    for lab in prep["bmi_labels"]:
        d[f"BMI_{lab}"] = (cat == lab).astype(int)
    return d


def validate(df):
    """Raise a clear error if the input is not usable."""
    if df is None or df.empty:
        raise ValueError("The file is empty: it has no rows.")
    cols = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED if c not in cols]
    if missing:
        raise ValueError(f"Wrong format: missing required column(s) {missing}. Required: {REQUIRED}")


def predict(raw, models=None, prep=None):
    """Return a table with the predictions of all 4 models for each row."""
    if models is None or prep is None:
        models, prep = load_artifacts()
    validate(raw)
    cleaned, log = clean(raw, prep)
    X = transform(cleaned, prep)
    out = pd.DataFrame(index=cleaned.index)
    out["Glucose (input)"] = cleaned["Glucose"].round(1)
    out["P1 Linear Regression: Glucose"] = models["p1_lecture"].predict(X[prep["reg_features"]]).round(1)
    out["P1 Random Forest: Glucose"] = models["p1_selfstudy"].predict(X[prep["reg_features"]]).round(1)
    for key, name in [("p2_lecture", "P2 Logistic Regression"), ("p2_selfstudy", "P2 Random Forest")]:
        proba = models[key].predict_proba(X[prep["clf_features"]])[:, 1]
        out[f"{name}: class"] = np.where(proba >= 0.5, "Diabetic", "Non-diabetic")
        out[f"{name}: P(diabetic)"] = proba.round(2)
    return out, cleaned, log


DEMO = pd.DataFrame([
    {"Pregnancies": 1, "Glucose": 89, "BloodPressure": 66, "SkinThickness": 23, "Insulin": 94, "BMI": 28.1, "DiabetesPedigreeFunction": 0.167, "Age": 21},
    {"Pregnancies": 8, "Glucose": 183, "BloodPressure": 64, "SkinThickness": 0, "Insulin": 0, "BMI": 23.3, "DiabetesPedigreeFunction": 0.672, "Age": 32},
    {"Pregnancies": 4, "Glucose": 150, "BloodPressure": 85, "SkinThickness": 35, "Insulin": 200, "BMI": 38.5, "DiabetesPedigreeFunction": 0.9, "Age": 45},
], index=["Patient A", "Patient B", "Patient C"])


def ask_one_patient():
    print("Enter the patient's values (press Enter to leave a value unknown -> median is used):")
    row = {}
    for col in REQUIRED:
        val = input(f"  {col}: ").strip()
        row[col] = val if val else np.nan
    return pd.DataFrame([row], index=["New patient"])


def main():
    ap = argparse.ArgumentParser(description="Predict glucose and diabetes with the saved models.")
    ap.add_argument("--file", help="CSV file with the required columns")
    ap.add_argument("--demo", action="store_true", help="use 3 built-in example patients")
    args = ap.parse_args()
    try:
        if args.file:
            path = Path(args.file)
            if not path.exists():
                raise FileNotFoundError(f"File not found: {path}")
            try:
                raw = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                raise ValueError("The file is empty.")
        elif args.demo:
            raw = DEMO
        else:
            raw = ask_one_patient()
        result, _, log = predict(raw)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    print("\nPreprocessing applied:")
    for line in log:
        print("  -", line)
    print("\nPredictions (loaded models, no retraining):")
    with pd.option_context("display.max_columns", 20, "display.width", 200):
        print(result.T.to_string())


if __name__ == "__main__":
    main()
