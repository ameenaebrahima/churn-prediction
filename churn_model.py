"""
Customer Churn Prediction Engine
================================
Predicts which customers will leave — and WHY.
  1. Train XGBoost classifier
  2. Evaluate (accuracy, precision, recall, ROC-AUC)
  3. Feature importance (what drives churn)
  4. Risk-score every customer + recommended action

Author: Amina — Business Analytics Portfolio
"""
import pandas as pd
import numpy as np
import json, os
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from xgboost import XGBClassifier

# ─── LOAD ─────────────────────────────────────────────────────────────────────
df = pd.read_csv("data/customers.csv")
print(f"📊 Loaded {len(df)} customers | Churn rate: {df['churned'].mean()*100:.1f}%\n")

# ─── FEATURE PREP ─────────────────────────────────────────────────────────────
df_enc = pd.get_dummies(df, columns=["contract_type"], drop_first=False)
feature_cols = [c for c in df_enc.columns if c not in ["customer_id", "churned"]]
X = df_enc[feature_cols]
y = df_enc["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# ─── TRAIN ────────────────────────────────────────────────────────────────────
model = XGBClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.1,
    subsample=0.9, eval_metric="logloss", random_state=42)
model.fit(X_train, y_train)
print("✅ XGBoost model trained")

# ─── EVALUATE ─────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred) * 100, 1),
    "precision": round(precision_score(y_test, y_pred) * 100, 1),
    "recall": round(recall_score(y_test, y_pred) * 100, 1),
    "f1": round(f1_score(y_test, y_pred) * 100, 1),
    "roc_auc": round(roc_auc_score(y_test, y_proba) * 100, 1),
}
cm = confusion_matrix(y_test, y_pred)
print(f"📈 Accuracy: {metrics['accuracy']}% | Recall: {metrics['recall']}% | ROC-AUC: {metrics['roc_auc']}%")

# ─── FEATURE IMPORTANCE ───────────────────────────────────────────────────────
importance = sorted(zip(feature_cols, model.feature_importances_),
                    key=lambda x: x[1], reverse=True)
nice_names = {
    "late_payments": "Late payments", "support_calls": "Support calls",
    "contract_type_Monthly": "Monthly contract", "usage_dropped": "Usage dropped",
    "tenure_months": "Tenure (months)", "monthly_charge_bhd": "Monthly charge",
    "auto_pay": "Auto-pay enabled", "contract_type_Yearly": "Yearly contract",
    "contract_type_2-Year": "2-Year contract",
}
top_features = [{"name": nice_names.get(f, f), "importance": round(float(imp)*100, 1)}
                for f, imp in importance[:7]]

print("\n🔍 TOP CHURN DRIVERS")
for f in top_features[:5]:
    print(f"   {f['name']:22s} {f['importance']:.1f}%")

# ─── SCORE ALL CUSTOMERS ──────────────────────────────────────────────────────
df["churn_risk"] = model.predict_proba(X)[:, 1]
def risk_band(p):
    if p >= 0.7: return "Critical"
    if p >= 0.5: return "High"
    if p >= 0.3: return "Medium"
    return "Low"
df["risk_band"] = df["churn_risk"].apply(risk_band)

band_counts = df["risk_band"].value_counts().to_dict()
risk_summary = []
band_actions = {
    "Critical": "Call within 48h — offer retention discount or contract upgrade",
    "High": "Send win-back offer, assign to retention team",
    "Medium": "Proactive check-in email, highlight unused features",
    "Low": "No action — healthy, focus on upsell",
}
band_colors = {"Critical": "#dc2626", "High": "#ea580c", "Medium": "#ca8a04", "Low": "#16a34a"}
for band in ["Critical", "High", "Medium", "Low"]:
    cnt = int(band_counts.get(band, 0))
    seg = df[df["risk_band"] == band]
    risk_summary.append({
        "band": band, "count": cnt,
        "pct": round(cnt/len(df)*100, 1),
        "avg_charge": round(seg["monthly_charge_bhd"].mean(), 2) if cnt else 0,
        "revenue_at_risk": round(seg["monthly_charge_bhd"].sum() * 12, 0) if cnt else 0,
        "action": band_actions[band], "color": band_colors[band],
    })

# Revenue at risk = annual value of Critical + High customers
rev_at_risk = df[df["risk_band"].isin(["Critical","High"])]["monthly_charge_bhd"].sum() * 12

# ─── EXPORT ───────────────────────────────────────────────────────────────────
os.makedirs("results", exist_ok=True)
df.to_csv("results/scored_customers.csv", index=False)

out = {
    "metrics": metrics,
    "confusion": {"tn": int(cm[0,0]), "fp": int(cm[0,1]), "fn": int(cm[1,0]), "tp": int(cm[1,1])},
    "top_features": top_features,
    "risk_bands": risk_summary,
    "kpis": {
        "total_customers": int(len(df)),
        "churn_rate": round(df["churned"].mean()*100, 1),
        "at_risk_count": int(band_counts.get("Critical",0) + band_counts.get("High",0)),
        "revenue_at_risk": round(rev_at_risk, 0),
        "model_recall": metrics["recall"],
    }
}
with open("results/churn_analysis.json", "w") as f:
    json.dump(out, f, indent=2)

print("\n" + "═"*60)
print(f"✅ Done! Model catches {metrics['recall']}% of churners")
print(f"   {out['kpis']['at_risk_count']} customers at risk")
print(f"   BD {rev_at_risk:,.0f}/year revenue at risk")
print("📁 Exports: results/scored_customers.csv, churn_analysis.json")
