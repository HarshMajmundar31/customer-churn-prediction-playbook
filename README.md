# Customer Churn Prediction & Action Playbook

An end-to-end Data Science project that predicts customer churn and automates business retention strategies.

## Project Architecture
1. **Data Generation (`data.py`):** Generates synthetic customer data.
2. **Data Extraction & SQL Analysis (`phase_1_sql_analysis.py`):** Extracted behavioral profiles and built cohort analysis.
3. **Predictive Modeling (`phase_2_ml_prediction.py`):** Trained an XGBoost Classifier to predict high-risk churners and evaluated performance.
4. **Model Explainability (SHAP):** Pinpointed exact drivers of churn (e.g., support ticket spikes, drop in feature usage), saved as `shap_summary.png`.
5. **Data Visualization (`phase_3_visualization.py`):** Created trend lines and behavioral profiles to identify critical drops in engagement, saved as `churn_analysis_plots.png`.
6. **Business Automation Playbook (`phase_4_playbook.py`):** Formulated a rules-based Python engine to trigger automated action items, saved as `churn_action_plan.csv`.

## Tech Stack
* Python (Pandas, NumPy, Matplotlib)
* SQLite
* XGBoost
* Scikit-learn
* SHAP (Shapley Additive exPlanations)

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run the full pipeline: `python main.py`
3. Alternatively, run individual scripts sequentially from Phase 1 to Phase 4.

## Project Structure
- `main.py`: Orchestrates the entire pipeline.
- `data.py`: Synthetic data generator.
- `phase_1_sql_analysis.py`: SQL-based exploratory data analysis.
- `phase_2_ml_prediction.py`: Machine learning model training and SHAP analysis.
- `phase_3_visualization.py`: Visualization of churn trends and metrics.
- `phase_4_playbook.py`: Generates actionable retention strategies.
- `requirements.txt`: Project dependencies.
