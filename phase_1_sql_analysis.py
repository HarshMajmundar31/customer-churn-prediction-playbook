import pandas as pd
import sqlite3

def run_sql_analysis():
    print("\n--- Phase 1: SQL Analysis ---")
    df = pd.read_csv('customer_churn_dataset.csv')
    conn = sqlite3.connect(':memory:')
    df.to_sql('subscriptions', conn, index=False)

    print("--- 1. Monthly Churn Trend ---")
    print(pd.read_sql("""
        SELECT STRFTIME('%Y-%m', cancel_date) AS month, COUNT(user_id) AS churned_users
        FROM subscriptions
        WHERE cancel_date IS NOT NULL
        GROUP BY month;
    """, conn))

    print("\n--- 2. Customer Type (New vs Old) Churn Rate ---")
    print(pd.read_sql("""
        SELECT
            CASE WHEN tenure_days < 30 THEN 'New' ELSE 'Old' END AS customer_type,
            ROUND(SUM(churned) * 100.0 / COUNT(user_id), 2) AS churn_rate_percent
        FROM subscriptions
        GROUP BY customer_type;
    """, conn))

    print("\n--- 3. Feature Usage Profile ---")
    print(pd.read_sql("""
        SELECT
            CASE WHEN churned = 1 THEN 'Churned' ELSE 'Active' END AS status,
            ROUND(AVG(core_feature_usage_monthly), 2) AS avg_monthly_usage
        FROM subscriptions
        GROUP BY churned;
    """, conn))

if __name__ == "__main__":
    run_sql_analysis()