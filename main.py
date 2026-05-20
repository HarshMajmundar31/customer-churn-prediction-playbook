import data
import phase_1_sql_analysis
import phase_2_ml_prediction
import phase_3_visualization
import phase_4_playbook
import os

def main():
    print("Starting Customer Churn Prediction & Action Playbook Pipeline...")

    # Phase 0: Data Generation
    data.generate_data()

    # Phase 1: SQL Analysis
    phase_1_sql_analysis.run_sql_analysis()

    # Phase 2: ML Prediction
    phase_2_ml_prediction.run_ml_prediction()

    # Phase 3: Visualization
    phase_3_visualization.run_visualization()

    # Phase 4: Playbook Generation
    phase_4_playbook.run_playbook()

    print("\nPipeline completed successfully!")
    print("Files generated:")
    print("- customer_churn_dataset.csv")
    print("- shap_summary.png")
    print("- churn_analysis_plots.png")
    print("- churn_action_plan.csv")

if __name__ == "__main__":
    main()
