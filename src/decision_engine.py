import os
import json
import joblib
import pandas as pd
import numpy as np
from src.data_preprocessing import CATEGORICAL_COLS, NUMERIC_COLS

class LoanDecisionEngine:
    def __init__(self, models_dir='models'):
        self.models_dir = models_dir
        self.model = None
        self.scaler = None
        self.encoders = None
        self.metrics = None
        self.feature_cols = None
        self.load_artifacts()

    def load_artifacts(self):
        model_path = os.path.join(self.models_dir, 'loan_model.pkl')
        scaler_path = os.path.join(self.models_dir, 'scaler.pkl')
        encoder_path = os.path.join(self.models_dir, 'encoders.pkl')
        metrics_path = os.path.join(self.models_dir, 'model_metrics.json')

        if not (os.path.exists(model_path) and os.path.exists(scaler_path)):
            # Retrain if missing
            from src.model_trainer import train_and_evaluate
            train_and_evaluate(models_dir=self.models_dir)

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.encoders = joblib.load(encoder_path)

        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                self.metrics = json.load(f)
                self.feature_cols = self.metrics.get('feature_cols', [])
        else:
            self.feature_cols = NUMERIC_COLS + CATEGORICAL_COLS + ['Monthly_Installment', 'Credit_to_Age_Ratio']

    def preprocess_input(self, raw_input):
        df = pd.DataFrame([raw_input])
        
        # Calculate engineered features
        df['Monthly_Installment'] = (df['Credit_amount'] / df['Duration']).round(2)
        df['Credit_to_Age_Ratio'] = (df['Credit_amount'] / df['Age']).round(2)

        # Encode categorical variables using fitted encoders
        for col in CATEGORICAL_COLS:
            if col in df.columns and col in self.encoders:
                le = self.encoders[col]
                val = str(df[col].values[0])
                if val in le.classes_:
                    df[col] = le.transform([val])[0]
                else:
                    df[col] = 0

        X = df[self.feature_cols]
        X_scaled = self.scaler.transform(X)
        return X_scaled, df

    def evaluate_applicant(self, raw_input):
        X_scaled, preprocessed_df = self.preprocess_input(raw_input)
        
        prob_approved = float(self.model.predict_proba(X_scaled)[0][1])
        prediction = int(prob_approved >= 0.50)

        # Risk Score (0 to 100 scale)
        risk_score = round(prob_approved * 100, 1)

        # Credit Grade
        if risk_score >= 90:
            grade = "AAA (Prime)"
            risk_level = "Very Low Risk"
        elif risk_score >= 80:
            grade = "AA (Low Risk)"
            risk_level = "Low Risk"
        elif risk_score >= 70:
            grade = "A (Moderate Risk)"
            risk_level = "Moderate Risk"
        elif risk_score >= 60:
            grade = "B (Subprime)"
            risk_level = "Subprime / Caution"
        elif risk_score >= 50:
            grade = "C (High Risk)"
            risk_level = "High Risk"
        else:
            grade = "F (Severe Risk)"
            risk_level = "Severe Default Risk"

        # Financial Calculations
        credit_amt = float(raw_input.get('Credit_amount', 3000))
        duration = float(raw_input.get('Duration', 24))
        monthly_inst = round(credit_amt / duration, 2)

        # Base Interest Rate calculation
        base_rate = 6.50
        risk_premium = max(0.0, (100.0 - risk_score) * 0.12)
        recommended_interest_rate = round(base_rate + risk_premium, 2)

        # Recommended Maximum Safe Loan Amount
        max_safe_loan = round(credit_amt * (risk_score / 75.0), -2)

        # Feature Attribution (Explainable AI reasoning)
        positive_factors = []
        risk_factors = []

        if raw_input.get('Housing') == 'own':
            positive_factors.append("Home ownership provides strong asset collateral.")
        elif raw_input.get('Housing') == 'rent':
            risk_factors.append("Renting status increases monthly debt obligation.")

        if raw_input.get('Saving_accounts') in ['rich', 'quite rich']:
            positive_factors.append("Substantial savings account reserves buffer against financial shocks.")
        elif raw_input.get('Saving_accounts') == 'little':
            risk_factors.append("Low savings balance offers limited liquidity reserve.")

        if raw_input.get('Checking_account') in ['rich', 'moderate']:
            positive_factors.append("Healthy checking account activity indicates active cash flow.")
        elif raw_input.get('Checking_account') == 'little':
            risk_factors.append("Minimal checking balance raises cash flow risk.")

        if duration <= 18:
            positive_factors.append("Short loan duration (<= 18 months) lowers long-term default exposure.")
        elif duration >= 36:
            risk_factors.append("Extended loan tenure (>= 36 months) increases macro default exposure.")

        if credit_amt <= 3000:
            positive_factors.append("Modest principal amount limits absolute loss exposure.")
        elif credit_amt >= 8000:
            risk_factors.append("High credit request elevates debt burden ratio.")

        if raw_input.get('Job', 2) >= 2:
            positive_factors.append("Skilled/highly-skilled employment status indicates income stability.")

        return {
            'status': "APPROVED" if prediction == 1 else "REJECTED",
            'is_approved': bool(prediction == 1),
            'risk_score': risk_score,
            'approval_probability': round(prob_approved * 100, 2),
            'credit_grade': grade,
            'risk_level': risk_level,
            'recommended_interest_rate': recommended_interest_rate,
            'max_safe_loan_amount': max(500, max_safe_loan),
            'monthly_installment': monthly_inst,
            'positive_factors': positive_factors if positive_factors else ["Standard profile metrics meet criteria."],
            'risk_factors': risk_factors if risk_factors else ["No severe risk flags detected."]
        }
