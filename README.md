# 🛡️ ChurnGuard — AI Churn Prediction

> **Know which customers will leave before they do** — and exactly why.

**Live demo →** `https://ameenaebrahima.github.io/churn-prediction/website/`

---

## 📌 The Problem

Losing customers is expensive — but most businesses only find out **after** a customer has already left. This model predicts churn **in advance**, scores every customer's risk, and explains the *why* so the retention team can act in time.

## 💡 The Result

> **BD 141,456/year in revenue identified as at-risk.**
> Model catches **82% of churners** (recall) with **94.1% ROC-AUC**.

---

## 📊 What It Does

| Feature | Output |
|---------|--------|
| **Churn prediction** | XGBoost model scores every customer 0–100% risk |
| **Risk banding** | Critical / High / Medium / Low with actions |
| **Explainability** | Feature importance shows *why* each driver matters |
| **Revenue at risk** | Quantifies the BD value of customers about to leave |
| **Retention playbook** | Concrete action per risk band |

---

## 🎯 Top Churn Drivers Found

| Driver | Importance |
|--------|-----------|
| Monthly contract | 30.9% |
| Usage dropped | 18.2% |
| Auto-pay enabled | 13.0% |
| Support calls | 11.9% |
| Late payments | 11.3% |

---

## 📈 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 88.6% |
| Precision | 83.7% |
| Recall | 82.2% |
| F1 Score | 83.0% |
| ROC-AUC | 94.1% |

---

## 📁 Project Structure

```
churn-prediction/
├── data/
│   ├── generate_data.py     # Subscription customer data (Bahrain)
│   └── customers.csv        # 2,000 customers
├── src/
│   └── churn_model.py       # XGBoost + evaluation + scoring
├── results/
│   ├── scored_customers.csv
│   └── churn_analysis.json
├── website/
│   └── index.html           # Interactive risk dashboard
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

```bash
git clone https://github.com/ameenaebrahima/churn-prediction.git
cd churn-prediction
pip install -r requirements.txt

python data/generate_data.py   # Generate the dataset
python src/churn_model.py      # Train & score
open website/index.html        # View the dashboard
```

---

## 🔬 Methodology

1. **Engineer features** — tenure, charges, support calls, payment behavior, contract, usage
2. **Train** — `XGBClassifier` (200 trees) learns churn patterns from labeled data
3. **Explain** — feature importance reveals *why*, not just a black-box score
4. **Score & act** — risk-band every customer, attach a retention action

---

## 🛠️ Tech Stack

`Python 3.11` · `XGBoost` · `scikit-learn` · `pandas` · `Chart.js`

---

## 🎓 About

**Project 3 of 5** in my Business Analytics portfolio. Demonstrates supervised ML (classification), model evaluation (precision/recall/ROC-AUC), explainable AI (feature importance), and turning predictions into revenue-saving action.

Built by **Amina** — Business Analytics, University of Bahrain · 2025
