"""
Diabetes project - Streamlit GUI (Bonus 1).

Run from the project folder:
    pip install streamlit
    streamlit run GUI/app.py

Upload a CSV (e.g. Dataset/modified_dataset.csv or Dataset/original_dataset.csv) to see:
data preview, cleaning summary, descriptive statistics, charts and the results of the 4 saved models.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Prediction"))
from predict import REQUIRED, clean, load_artifacts, predict, transform, validate  # noqa: E402

st.set_page_config(page_title="Diabetes Risk Analysis", page_icon="🩺", layout="wide")
st.title("🩺 Diabetes Risk Analysis")
st.caption("ISD211 Final Project · Pima Indians Diabetes data · Linear/Logistic Regression vs. Random Forest")


@st.cache_resource
def get_models():
    return load_artifacts(ROOT / "Models")


# ---------- 1. File selection ----------
uploaded = st.file_uploader("Choose a CSV data file", type=["csv"])
if uploaded is None:
    st.info(f"Upload a CSV file to start. It must contain these columns: {', '.join(REQUIRED)} "
            "(and optionally Outcome).")
    st.stop()

# ---------- Error handling: empty / wrong format ----------
try:
    raw = pd.read_csv(uploaded)
except pd.errors.EmptyDataError:
    st.error("❌ The file is empty. Please upload a CSV that contains data.")
    st.stop()
except (pd.errors.ParserError, UnicodeDecodeError):
    st.error("❌ Wrong format: the file could not be read as a CSV.")
    st.stop()
try:
    validate(raw)
except ValueError as e:
    st.error(f"❌ {e}")
    st.stop()
try:
    models, prep = get_models()
except FileNotFoundError as e:
    st.error(f"❌ {e}")
    st.stop()

# ---------- 2. Preview + cleaning summary ----------
cleaned, log = clean(raw, prep)
c1, c2, c3 = st.columns(3)
c1.metric("Rows uploaded", len(raw))
c2.metric("Rows after cleaning", len(cleaned))
c3.metric("Columns after cleaning", cleaned.shape[1])

tab_data, tab_stats, tab_charts, tab_models = st.tabs(["📄 Data & cleaning", "📊 Statistics", "📈 Charts", "🤖 Model results"])
with tab_data:
    st.subheader("Preview of the loaded data")
    st.dataframe(raw.head(20))
    st.subheader("Cleaning steps applied")
    for line in log:
        st.markdown(f"- {line}")
    st.subheader("Cleaned data")
    st.dataframe(cleaned.head(20))

# ---------- 3. Descriptive statistics ----------
with tab_stats:
    st.subheader("Key descriptive statistics")
    s = cleaned[REQUIRED]
    stats = pd.DataFrame({"mean": s.mean(), "median": s.median(), "mode": s.mode().iloc[0], "min": s.min(),
                          "max": s.max(), "range": s.max() - s.min(), "variance": s.var(), "std": s.std(),
                          "Q1": s.quantile(.25), "Q3": s.quantile(.75), "P90": s.quantile(.90)})
    st.dataframe(stats.style.format("{:.2f}"))
    if "Outcome" in cleaned:
        st.write(f"Diabetes rate in this file: **{cleaned['Outcome'].mean():.1%}**")

# ---------- 4. Charts ----------
with tab_charts:
    col_a, col_b = st.columns(2)
    hue = cleaned["Outcome"].map({0: "Non-diabetic", 1: "Diabetic"}) if "Outcome" in cleaned else None
    with col_a:
        feat = st.selectbox("Histogram of", REQUIRED, index=1)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(x=cleaned[feat], hue=hue, kde=True, ax=ax, bins=30)
        ax.set(title=f"Distribution of {feat}", xlabel=feat, ylabel="Number of patients")
        st.pyplot(fig)
    with col_b:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(x=cleaned["Glucose"], y=cleaned["BMI"], hue=hue, alpha=0.7, ax=ax)
        ax.set(title="Glucose vs. BMI", xlabel="Glucose (mg/dL)", ylabel="BMI (kg/m²)")
        st.pyplot(fig)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(cleaned.corr(numeric_only=True), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation heatmap")
    st.pyplot(fig)

# ---------- 5. Model results ----------
with tab_models:
    result, _, _ = predict(raw, models, prep)
    st.subheader("Predictions of the 4 saved models (no retraining)")
    st.dataframe(result.head(50))
    st.download_button("Download all predictions (CSV)", result.to_csv().encode(), "predictions.csv", "text/csv")

    st.subheader("Performance on this file")
    X = transform(cleaned, prep)
    y_g = cleaned["Glucose"]
    reg_rows = {}
    for key, name in [("p1_lecture", "Linear Regression"), ("p1_selfstudy", "Random Forest Regressor")]:
        p = models[key].predict(X[prep["reg_features"]])
        mse = mean_squared_error(y_g, p)
        reg_rows[name] = {"MAE": mean_absolute_error(y_g, p), "MSE": mse, "RMSE": np.sqrt(mse), "R²": r2_score(y_g, p)}
    st.markdown("**Problem 1: Regression (predict Glucose)**")
    st.dataframe(pd.DataFrame(reg_rows).T.style.format("{:.3f}"))
    if "Outcome" in cleaned:
        y = cleaned["Outcome"]
        clf_rows, cms = {}, {}
        for key, name in [("p2_lecture", "Logistic Regression"), ("p2_selfstudy", "Random Forest Classifier")]:
            p = models[key].predict(X[prep["clf_features"]])
            clf_rows[name] = {"Accuracy": accuracy_score(y, p), "Precision": precision_score(y, p),
                              "Recall": recall_score(y, p), "F1-score": f1_score(y, p)}
            cms[name] = confusion_matrix(y, p)
        st.markdown("**Problem 2: Classification (predict Outcome)**")
        st.dataframe(pd.DataFrame(clf_rows).T.style.format("{:.3f}"))
        cols = st.columns(2)
        for col, (name, cm) in zip(cols, cms.items()):
            fig, ax = plt.subplots(figsize=(4, 3.4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                        xticklabels=["Non-diabetic", "Diabetic"], yticklabels=["Non-diabetic", "Diabetic"])
            ax.set(title=f"Confusion matrix: {name}", xlabel="Predicted", ylabel="Actual")
            col.pyplot(fig)
        st.caption("Note: if the file contains the training data, these scores are optimistic. "
                   "The honest test-set scores are in the notebook.")
    else:
        st.info("The file has no Outcome column, so only predictions are shown for Problem 2.")
    st.markdown("**Test-set scores from the notebook**")
    st.json(prep["metrics"], expanded=False)
