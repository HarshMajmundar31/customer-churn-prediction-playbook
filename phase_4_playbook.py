import pandas as pd

def run_playbook():
    print("\n--- Phase 4: Business Automation Playbook ---")
    df = pd.read_csv('customer_churn_dataset.csv')

    def assign_action(row):
        if row['days_since_last_login'] > 14 and row['churned'] == 0:
            return "Send re-engagement email + 10% discount"
        elif row['support_tickets'] >= 3 and row['churned'] == 0:
            return "Assign to Customer Success Manager (High friction)"
        elif row['core_feature_usage_monthly'] < 10 and row['churned'] == 0:
            return "Trigger in-app core feature tutorial"
        return "Active - Monitor"

    df['action_plan'] = df.apply(assign_action, axis=1)

    print("--- Automated Churn Playbook Tasks (Sample) ---")
    actions = df[df['action_plan'] != "Active - Monitor"][['user_id', 'action_plan']]
    print(actions.head(10).to_string(index=False))

    actions.to_csv('churn_action_plan.csv', index=False)
    print(f"\nFull action plan saved to 'churn_action_plan.csv' ({len(actions)} actions).")

if __name__ == "__main__":
    run_playbook()