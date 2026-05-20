import pandas as pd
import matplotlib.pyplot as plt

def run_visualization():
    print("\n--- Phase 3: Data Visualization ---")
    df = pd.read_csv('customer_churn_dataset.csv')
    df['cancel_date'] = pd.to_datetime(df['cancel_date'])

    plt.figure(figsize=(15, 5))

    # 1. Monthly Churn Trend
    plt.subplot(1, 3, 1)
    churn_trend = df.dropna(subset=['cancel_date']).groupby(df['cancel_date'].dt.to_period('M')).size()
    if not churn_trend.empty:
        churn_trend.plot(kind='line', marker='o', color='blue')
    plt.title('Monthly Churn Trend')
    plt.xlabel('Month')
    plt.ylabel('Number of Churned Users')

    # 2. Customer Type (New vs Old)
    plt.subplot(1, 3, 2)
    df['customer_type'] = df['tenure_days'].apply(lambda x: 'New (<30 days)' if x < 30 else 'Old (>30 days)')
    churn_rate = df.groupby('customer_type')['churned'].mean() * 100
    churn_rate.plot(kind='bar', color=['skyblue', 'salmon'])
    plt.title('Churn Rate by Customer Type (%)')
    plt.ylabel('Churn Rate (%)')
    plt.xticks(rotation=0)

    # 3. Feature Usage Profile
    plt.subplot(1, 3, 3)
    usage_avg = df.groupby('churned')['core_feature_usage_monthly'].mean()
    usage_avg.plot(kind='bar', color=['lightgreen', 'red'])
    plt.title('Avg Monthly Feature Usage')
    plt.xticks(ticks=[0, 1], labels=['Active', 'Churned'], rotation=0)

    plt.tight_layout()
    plt.savefig('churn_analysis_plots.png')
    print("Visualization plots saved as 'churn_analysis_plots.png'")
    # plt.show() # Disabled for automated run

if __name__ == "__main__":
    run_visualization()