"""
Customer Churn Dataset Generator
Simulates a Bahrain subscription business (telecom / gym / streaming)
with realistic features that drive churn.
"""
import pandas as pd
import numpy as np

np.random.seed(42)
N = 2000

# Generate features
tenure = np.random.gamma(2, 12, N).clip(1, 72).astype(int)  # months
monthly_charge = np.random.normal(18, 7, N).clip(5, 45).round(2)  # BHD
support_calls = np.random.poisson(1.5, N).clip(0, 12)
late_payments = np.random.poisson(0.8, N).clip(0, 8)
contract = np.random.choice(["Monthly", "Yearly", "2-Year"], N, p=[0.55, 0.30, 0.15])
auto_pay = np.random.choice([1, 0], N, p=[0.6, 0.4])
usage_drop = np.random.choice([1, 0], N, p=[0.3, 0.7])  # usage dropped last month

# Churn probability driven by realistic factors
churn_score = (
    -2.0
    + 0.04 * (12 - np.minimum(tenure, 12))      # new customers churn more
    + 0.05 * monthly_charge / 10                 # expensive = more churn
    + 0.35 * support_calls                       # frustration
    + 0.45 * late_payments                       # payment friction
    + 1.2 * (contract == "Monthly")              # no commitment
    - 0.8 * auto_pay                             # auto-pay = sticky
    + 1.0 * usage_drop                           # disengagement signal
    + np.random.normal(0, 0.5, N)
)
churn_prob = 1 / (1 + np.exp(-churn_score))
churned = (churn_prob > 0.5).astype(int)

df = pd.DataFrame({
    "customer_id": [f"SUB{1000+i}" for i in range(N)],
    "tenure_months": tenure,
    "monthly_charge_bhd": monthly_charge,
    "support_calls": support_calls,
    "late_payments": late_payments,
    "contract_type": contract,
    "auto_pay": auto_pay,
    "usage_dropped": usage_drop,
    "churned": churned,
})

df.to_csv("data/customers.csv", index=False)
print(f"✅ Generated {len(df)} customers")
print(f"   Churn rate: {df['churned'].mean()*100:.1f}%")
print(f"   Churned: {df['churned'].sum()} | Retained: {(1-df['churned']).sum()}")
