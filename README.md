# 💳 Automated Financial Credit & Loan Decision Engine

An end-to-end Machine Learning automated underwriting & decisioning engine built using Python, Scikit-Learn, and Streamlit, trained on the **German Credit Risk Dataset**.

---

## 🌟 Features

- **⚡ Real-Time Instant Loan Decisioning**: Predicts `APPROVED` vs `REJECTED` status instantly based on applicant financial background (Age, Savings, Checking account, Credit Amount, Duration, Housing).
- **🎯 Credit Risk Scoring & Tiering**: Calculates Risk Score (0–100) and assigns Credit Rating Tiers (`AAA Prime` down to `F Severe Risk`).
- **💡 Explainable AI (XAI)**: Highlights key positive drivers and risk factors influencing every credit decision.
- **💰 Dynamic Financial Recommendations**: Computes maximum safe loan cap, monthly installment estimates, and risk-adjusted recommended APR interest rates.
- **📊 Batch Application Scoring**: Process bulk applicant CSV files in seconds with interactive visual analytics and exportable decision reports.
- **📈 Model Performance Dashboard**: Real-time inspection of ROC-AUC curves, confusion matrices, and feature importance rankings.
- **🎛️ Scenario Simulator & Stress Tester**: Live parameter sliders for bank underwriters to perform "What If" sensitivity analysis.

---

## 📂 Repository Structure

```
Gen-ai/
├── .streamlit/
│   └── config.toml             # Custom theme & dark mode glassmorphism
├── data/
│   └── german_credit_data.csv   # German Credit Risk Dataset (1,000 observations)
├── models/
│   ├── loan_model.pkl          # Trained Random Forest Classifier
│   ├── scaler.pkl              # StandardScaler pipeline
│   ├── encoders.pkl            # Categorical encoders
│   └── model_metrics.json      # Performance metrics & ROC curve data
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py   # Feature engineering & preprocessing logic
│   ├── model_trainer.py        # Automated ML model comparison & evaluation
│   └── decision_engine.py      # Real-time evaluation & XAI attribution logic
├── app.py                      # Main Streamlit Web Application Dashboard
├── train_model.py              # CLI utility to retrain ML pipeline
├── requirements.txt            # Dependency specs for Streamlit Cloud deployment
├── .gitignore                  # Git ignore rules
└── README.md                   # Project documentation
```

---

## 🚀 Local Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/venugopalreddychittela/Gen-ai.git
   cd Gen-ai
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the ML Model** (Optional - pre-trained model is included):
   ```bash
   python train_model.py
   ```

4. **Launch the Streamlit Dashboard**:
   ```bash
   streamlit run app.py
   ```

---

## ☁️ Deployment to Streamlit Community Cloud

This repository is pre-configured for 1-click deployment on **Streamlit Community Cloud**:

1. Go to [share.streamlit.io](https://share.streamlit.io).
2. Connect your GitHub account and select repository: `venugopalreddychittela/Gen-ai`.
3. Set **Main file path** to `app.py`.
4. Click **Deploy**! 🚀

---

## 📊 Dataset Reference

- **Dataset**: UCI German Credit Risk Dataset
- **Sample Size**: 1,000 observations
- **Target Variable**: `Risk` (`good` = Approved, `bad` = Rejected)
- **Key Attributes**: Age, Sex, Job Skill, Housing, Savings Account, Checking Account, Credit Amount, Duration, Purpose.
