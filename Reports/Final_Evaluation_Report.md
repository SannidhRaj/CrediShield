# Credit Risk Assessment & Default Prediction — Final Evaluation Report

**Author:** Sannidh Raj  
**Model Artifact:** `models/champion_model.joblib`  
**Evaluation Notebook:** `Notebook/Final_Evaluation.ipynb`  
**Decision Threshold:** `0.59` (Optimized for Risk-Precision Balance)

---

## 1. Executive Summary

This report documents the final holdout test evaluation, probability calibration, risk-decile ranking power, explainability analysis, and production inference readiness of the **Credit Risk Assessment & Default Prediction System**.

Trained and evaluated on the **Default of Credit Card Clients Dataset** (30,000 total records; 6,000 unseen test records across 36 engineered features), the champion **`StackingClassifier`** achieves **81.35% overall accuracy** and **60.88% default precision** at an optimized decision threshold of **`0.59`**, while maintaining a single-customer inference latency of **23.07 ms** for real-time deployment.

---

## 2. Champion Model & Artifact Architecture

The serialized production bundle (`models/champion_model.joblib`) packages all components required for low-latency scoring and live explainability:

| Component Key | Description | Specification |
| :--- | :--- | :--- |
| `model` | Primary ensemble classifier | `StackingClassifier` (36 input features) |
| `threshold` | Business-calibrated decision cutoff | `0.59` |
| `features` | Ordered feature schema enforced at inference | 36 engineered & preprocessed features |
| `lgb_explainer_model` | Fast tree surrogate for real-time SHAP attributions | LightGBM TreeExplainer backend |

---

## 3. Holdout Test Performance (Threshold = `0.59`)

Evaluating the champion model on the unseen test split ($N = 6,000$; 4,673 Non-Defaulters and 1,327 Defaulters) yields the following classification breakdown:

### Confusion Matrix Breakdown

| Actual \ Predicted | Predicted: No Default (`0`) | Predicted: Default (`1`) | Total Actual |
| :--- | :---: | :---: | :---: |
| **Actual: No Default (`0`)** | **4,299** (True Negative) | **374** (False Positive) | **4,673** |
| **Actual: Default (`1`)** | **745** (False Negative) | **582** (True Positive) | **1,327** |
| **Total Predicted** | **5,044** | **956** | **6,000** |

### Key Classification Metrics

* **Overall Accuracy:** `81.35%` (`4,881 / 6,000`)
* **Default Precision (Class 1):** `60.88%` (`582 / 956` flagged accounts are true defaulters)
* **Default Recall / Sensitivity (Class 1):** `43.86%` (`582 / 1,327` total defaulters captured at threshold `0.59`)
* **Default F1-Score (Class 1):** `0.510`
* **Specificity / True Negative Rate (Class 0):** `92.00%` (`4,299 / 4,673` safe customers retained without false friction)

---

## 4. Risk-Decile Ranking & Cumulative Capture Analysis

In credit underwriting and collections, ranking customers by risk score is often more actionable than binary classification alone. Customers in the test set were segmented into 10 equal-sized risk deciles (Decile 1 = Top 10% highest predicted default risk):

![Confusion Matrix and Cumulative Defaulter Capture by Risk Decile](Figures/Final_Evaluation/champion_decile_evaluation.png)

* **Top-Decile Concentration:** The model demonstrates strong upward lift over the random baseline across the highest-risk deciles, allowing risk teams to capture a disproportionate share of defaults by targeting only the top 10%–30% of accounts.
* **Operational Trade-off:** Raising the cutoff from `0.50` to `0.59` suppresses false alarms on creditworthy customers (`92.00%` specificity) while preserving high precision (`60.88%`) on escalated accounts.

---

## 5. Probability Calibration & Reliability

Because credit risk pipelines rely on predicted probabilities for risk-based pricing and limit management, probability reliability was verified using a 10-bin calibration curve and **Brier Score Loss**:

![Probability Calibration Curve](Figures/Final_Evaluation/champion_calibration_curve.png)

* **Brier Score Loss:** **`0.192`** (lower indicates tighter alignment between predicted probabilities and observed default frequencies).
* **Calibration Behavior:** Predicted probabilities track monotonically upward with actual default rates across risk bins, with slight conservatism in the `0.35–0.65` mid-to-high probability range where the `0.59` decision threshold operates[span_22](start_span)[span_22](end_span).

---

## 6. Global & Local Explainability (SHAP Analysis)

To ensure regulatory transparency and clear reason codes for credit decisions, SHAP values were computed across the test set[span_23](start_span)[span_23](end_span):

### Global Feature Drivers

![SHAP Global Feature Impact Beeswarm](Figures/Final_Evaluation/shap_beeswarm_summary.png)

![Top 10 Features Driving Default Risk](Figures/Final_Evaluation/shap_feature_importance_bar.png)

* **Primary Risk Signals:** Recent repayment delinquency status (such as `PAY_0` and multi-month delay indicators), credit utilization ratios, and granted credit limits (`LIMIT_BAL`) dominate global default risk attributions.
* **Directional Consistency:** Severe or repeated payment delays strongly push SHAP values positive (higher default probability), whereas consistent on-time/advance repayments and higher credit buffers pull risk scores negative.

### Individual Customer Risk Attribution

![Single Customer SHAP Waterfall Explanation](Figures/Final_Evaluation/shap_customer_waterfall.png)

* Every individual prediction can be decomposed into additive feature contributions relative to the baseline population risk, enabling transparent adverse-action explanations in the user interface.

---

## 7. Production Inference Readiness & Business Recommendations

### Deployment Sanity Check
* **Artifact Reload & Schema Match:** Verified end-to-end deserialization of `champion_model.joblib` with exact 36-feature alignment.
* **Inference Latency:** **`23.07 ms`** per single customer scoring request on local CPU hardware—well within real-time interactive thresholds for Streamlit deployment (`app.py`).

### Actionable Risk Policy Recommendations
1. **Tiered Intervention Strategy:**
   * **Deciles 1–2 (Highest Risk):** Trigger proactive payment reminders, temporary credit limit freezes, or manual underwriting review before statement due dates.
   * **Deciles 3–4 (Moderate Watchlist):** Offer automated EMI restructuring or minimum-due nudges without restricting card usage.
   * **Deciles 5–10 (Low Risk):** Maintain frictionless credit access and eligibility for limit upgrades (`92.00%` specificity minimizes customer churn).
2. **Ongoing Monitoring:** Track monthly population stability (PSI) on recent repayment status features (`PAY_0`–`PAY_6`) and recalibrate the `0.59` threshold if macroeconomic default rates shift.
