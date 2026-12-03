# Customer Churn Prediction & Action Playbook

An end-to-end Data Science project that predicts customer churn and automates business retention strategies.

## ChurnIQ web preview

Use Python 3.13. From the repository root in PowerShell, create the environment,
install the pinned dependencies, and launch the public preview.

```powershell
py -3.13 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open **Dataset Workspace** to explore the built-in fictional customers. Select
**Yes** as the churned value to view historical analytics and try model training.
Choose **No churn labels** to view descriptive analytics.

For local upload testing, stop the server and enable uploads on a loopback
address. Use synthetic or public files. Leave the flag unset for any shared
preview, and do not proxy the upload-enabled server to a public address.

```powershell
$env:CHURNIQ_LOCAL_UPLOADS = "1"
.\venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1
# After stopping the server
Remove-Item Env:CHURNIQ_LOCAL_UPLOADS
```

The workspace accepts comma-delimited CSV and tabular XLSX and reads the first
worksheet. Use unique, non-empty headers, up to 20 MB per file, 20,000 data rows,
100 columns, and 500,000 data cells. XLSX archives are limited to 40 MiB of
expanded content and 128 ZIP entries. Workbooks containing embedded binary
content such as images are unsupported. The app keeps the current dataset and
its results in the active Streamlit session.

Run the regression suite from the repository root with:

```powershell
.\venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

## Original project architecture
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
