# CreditShield — Credit Risk Assessment & Default Prediction System

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3%2B-2E8B57)](https://lightgbm.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-6A5ACD)](https://shap.readthedocs.io/)
[![Live App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://APNA-STREAMLIT-URL.streamlit.app)

**Live Dashboard:** [Launch CreditShield Web App](https://creditshield-risk.streamlit.app/)

**CreditShield** is an end-to-end Machine Learning credit underwriting and default prediction system built on the **Default of Credit Card Clients Dataset** ($30,000$ records). The pipeline covers data auditing, exploratory analysis, domain feature engineering ($36$ engineered features), benchmarking across $11$ individual classifiers and ensemble architectures, probability calibration, SHAP explainability, and a custom-themed **Streamlit** web application (`app.py`).

---

## Key Highlights & Model Performance

* **Champion Architecture:** `StackingClassifier` ensemble trained on **36 domain-engineered features** capturing repayment delinquency streaks, credit utilization ratios, and payment-to-bill ratios.
* **Business-Calibrated Cutoff (`0.59`):** Decision threshold tuned to protect creditworthy customers from unnecessary friction while maintaining high precision on escalated high-risk accounts.
* **Low-Latency Inference:** **`23.07 ms`** single-applicant scoring latency on local CPU hardware.
* **Built-In Explainable AI (SHAP):** Bundled LightGBM `TreeExplainer` surrogate generates applicant-level SHAP risk attributions directly inside the web dashboard.

### Holdout Test Set Metrics ($N = 6,000$ Unseen Records)

| Evaluation Metric | Score | Underwriting Interpretation |
| :--- | :---: | :--- |
| **Overall Accuracy** | **81.35%** | Strong overall classification across balanced business constraints |
| **Specificity (Safe Retention)** | **92.00%** | Minimizes false declines / friction on creditworthy customers |
| **Default Precision** | **60.88%** | High confidence when flagging an account for risk intervention |
| **Default Recall** | **43.86%** | Captures highest-risk defaulters concentrated in top risk deciles |
| **Brier Score Loss** | **0.192** | Well-calibrated predicted probabilities for risk tiering |

---

## Visual Results & Explainability

### Risk-Decile Capture & Confusion Matrix (Threshold = `0.59`)
![Confusion Matrix and Cumulative Defaulter Capture](Reports/Figures/Final_Evaluation/champion_decile_evaluation.png)

### Global Feature Impact (SHAP Summary)
![SHAP Global Feature Impact Beeswarm](Reports/Figures/Final_Evaluation/shap_beeswarm_summary.png)

> For full statistical evaluation, reliability diagrams, and underwriting policy tiers, see **[Reports/Final_Evaluation_Report.md](Reports/Final_Evaluation_Report.md)**.

---

## Project Structure

```text
Credit Card Default/
├── .streamlit/
│   └── config.toml                         # Custom Streamlit theme & UI styling
│
├── Data/
│   ├── (RAW)UCI_Credit_Card.csv            # Original UCI dataset (30,000 records, 25 columns)
│   ├── (Processed)credit_data_cleaned.csv  # Cleaned dataset after anomaly & type fixes
│   ├── credit_data_final.csv               # Engineered dataset with 36 domain features
│   ├── X_test.csv                          # Holdout test feature matrix (6,000 rows)
│   └── y_test.csv                          # Holdout test target labels
│
├── models/
│   ├── champion_model.joblib               # Serialized StackingClassifier, threshold (0.59), schema & SHAP explainer
│   └── test_data.joblib                    # Serialized test split bundle for fast evaluation
│
├── Notebook/
│   ├── Data_Understanding.ipynb            # Schema inspection & target distribution audit
│   ├── EDA.ipynb                           # Univariate/bivariate analysis & delinquency trends
│   ├── Data_Preprocessing.ipynb            # Data cleaning, outlier handling & train/test split
│   ├── Feature_Engineering.ipynb           # Creation of 36 domain-specific financial ratios
│   ├── Model.ipynb                         # Benchmarking 11 classifiers + Soft Voting & Stacking ensembles
│   └── Final_Evaluation.ipynb              # Holdout metrics, decile lift, calibration & SHAP diagnostics
│
├── Reports/
│   ├── Figures/
│   │   ├── Eda/                            # Exploratory data analysis plots
│   │   ├── Feature_Analysis/               # Feature importance & SHAP feature diagnostics
│   │   ├── Final_Evaluation/               # Decile lift, calibration curve & waterfall plots
│   │   └── Model/                          # ROC & Precision-Recall curves for all 11 models & ensembles
│   └── Final_Evaluation_Report.md          # Executive model evaluation & risk policy report
│
├── app.py                                  # CreditShield interactive Streamlit underwriting & batch scoring app
├── requirements.txt                        # Python dependencies for local & cloud deployment
└── .gitignore                              # Git exclusion rules
