# From Raw Data to Predictive Insights: Diabetes Risk Analysis

ISD211 Final Project · Data Science Program · Future University in Egypt

Team: (Omar Mostafa – 20241581), (Omar Sameh – 20244056), (Ahmed Khater – 20242271)

**Google Colab notebook:** _(https://colab.research.google.com/drive/1YT7KkWPTPKp1xSX0GaoB8kPXt9KV3j7F?usp=sharing)
**GitHub**(https://github.com/omar-zx/diabetes-DS)__

## Project summary
We apply the full data science workflow to the **Pima Indians Diabetes Database**
([Kaggle: salihacur/diabetes](https://www.kaggle.com/datasets/salihacur/diabetes), 768 patients, 8 features + binary `Outcome`).

| Part | What we did |
|---|---|
| Inspection | Found hidden missing values (impossible zeros in Glucose, BloodPressure, SkinThickness, Insulin, BMI) and outliers. Created a documented **modified** copy with 7 more problem types (missing values, duplicates, wrong data types, inconsistent labels, inconsistent formatting, unrealistic values, irrelevant columns). |
| Cleaning | 788 × 11 messy rows → **768 × 9 clean rows**, 0 remaining quality issues. |
| Transformation | Binning (BMI/Age), log transform, feature engineering, one-hot encoding, standardization. |
| Statistics & visuals | Full descriptive statistics + 6 interpreted charts. |
| Modeling (Track A) | **Problem 1 – Regression:** predict `Glucose` with Linear Regression vs. Random Forest Regressor. **Problem 2 – Classification:** predict `Outcome` with Logistic Regression vs. Random Forest Classifier. |
| Bonus | Saved models + prediction script + Streamlit GUI. |

### Key results (test set, 20%)
| Problem | Model | Main metrics |
|---|---|---|
| Regression (Glucose) | **Linear Regression** | MAE 21.8 · RMSE 27.1 · R² 0.27 |
| | Random Forest Regressor | MAE 22.1 · RMSE 27.9 · R² 0.23 |
| Classification (Outcome) | **Logistic Regression** | Accuracy 0.77 · Precision 0.63 · Recall 0.81 · F1 0.71 |
| | Random Forest Classifier | Accuracy 0.75 · Precision 0.61 · Recall 0.78 · F1 0.68 |

Glucose, BMI and Age are the strongest risk factors; patients with glucose ≥ 140 mg/dL **and** BMI ≥ 30 have a 76% diabetes rate.

## Folder structure
```
Project/
├── Dataset/          original_dataset.csv, modified_dataset.csv, cleaned_dataset.csv
├── Notebook/         project.ipynb   (main code, all outputs visible)
├── Models/           problem1_lecture.joblib, problem1_selfstudy.joblib,
│                     problem2_lecture.joblib, problem2_selfstudy.joblib, preprocessors.joblib
├── GUI/              app.py          (Streamlit app)
├── Prediction/       predict.py      (loads saved models, no retraining)
├── Screenshots/      visualizations/, model_evaluation/, predictions/, gui/
├── requirements.txt
└── README.md
```

## How to run
### 1. Notebook on Google Colab (recommended)
1. Open `Notebook/project.ipynb` in Colab (File → Upload notebook, or open it from GitHub).
2. Runtime → **Run all**. The dataset is downloaded from an online source (no local path needed),
   and all outputs (datasets, models, screenshots) are written to `/content/Project/`.

### 2. Locally
```bash
pip install -r requirements.txt
cd Notebook && jupyter notebook project.ipynb    # outputs go to the Project/ folders
```

### 3. Prediction tool (Bonus)
```bash
python Prediction/predict.py --demo                       # 3 example patients
python Prediction/predict.py                              # type one patient's values
python Prediction/predict.py --file Dataset/modified_dataset.csv
```

### 4. GUI (Bonus)
```bash
streamlit run GUI/app.py
```
Upload any CSV with the columns `Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI,
DiabetesPedigreeFunction, Age` (optionally `Outcome`). The app shows a preview, the cleaning steps,
statistics, charts and the results of the 4 saved models, and clear errors for empty or wrongly formatted files.
