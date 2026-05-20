import pandas as pd
import xgboost as xgb
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt

def run_ml_prediction():
    print("\n--- Phase 2: ML Prediction ---")
    df = pd.read_csv('customer_churn_dataset.csv')
    df = df.drop(columns=['cancel_date', 'signup_date', 'user_id'])

    X = df.drop(columns=['churned'])
    y = df['churned']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = xgb.XGBClassifier(eval_metric='logloss')
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"Model Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig('shap_summary.png')
    print("SHAP summary plot saved as 'shap_summary.png'")
    # plt.show() # Disabled for automated run

if __name__ == "__main__":
    run_ml_prediction()