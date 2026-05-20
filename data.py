import pandas as pd
import numpy as np

np.random.seed(42)
n_users = 5000

df = pd.DataFrame({
    'user_id': range(1, n_users + 1),
    'signup_date': pd.to_datetime('2025-01-01') + pd.to_timedelta(np.random.randint(0, 365, n_users), unit='D'),
    'tenure_days': np.random.randint(1, 730, n_users),
    'days_since_last_login': np.random.randint(0, 30, n_users),
    'core_feature_usage_monthly': np.random.randint(0, 50, n_users),
    'support_tickets': np.random.randint(0, 6, n_users),
    'ltv_score': np.random.uniform(50, 1500, n_users).round(2),
    'churned': np.random.choice([0, 1], p=[0.75, 0.25], size=n_users)
})

# Generate cancellation dates for churned users
df['cancel_date'] = df.apply(
    lambda row: row['signup_date'] + pd.to_timedelta(row['tenure_days'], unit='D') if row['churned'] == 1 else pd.NaT,
    axis=1
)

def generate_data():
    df.to_csv('customer_churn_dataset.csv', index=False)
    print("Data generated and saved to 'customer_churn_dataset.csv'")

if __name__ == "__main__":
    generate_data()