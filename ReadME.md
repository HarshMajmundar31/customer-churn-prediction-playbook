# Customer Churn Prediction & Action Playbook

An end-to-end Data Science project that predicts customer churn and automates business retention strategies.

## Project Architecture
1. **Data Extraction (SQL):** Extracted behavioral profiles and built cohort analysis.
2. **Predictive Modeling (Machine Learning):** Trained an XGBoost Classifier to predict high-risk churners.
3. **Model Explainability (SHAP):** Pinpointed exact drivers of churn (e.g., support ticket spikes, drop in feature usage).
4. **Data Visualization (Matplotlib):** Created trend lines and behavioral profiles to identify critical drops in engagement.
5. **Business Automation (Playbook):** Formulated a rules-based Python engine to trigger automated action items (discounts, tutorials) based on user risk profiles.

## Tech Stack
* Python (Pandas, NumPy, Matplotlib)
* SQLite
* XGBoost
* SHAP (Shapley Additive exPlanations)

## How to Run
1. Install dependencies: `pip install xgboost shap matplotlib pandas`
2. Run scripts sequentially from Phase 1 to Phase 4.
