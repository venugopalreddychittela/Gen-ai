import os
import sys
import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Add root directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.decision_engine import LoanDecisionEngine
from src.data_preprocessing import generate_german_credit_dataset

# Page Configuration
st.set_page_config(
    page_title="Automated Financial Credit & Loan Decision Engine",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (CSS)
st.markdown("""
<style>
    /* Dark Theme & Glassmorphism Styling */
    .main {
        background-color: #0F172A;
        color: #F8FAFC;
    }
    .stApp {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
    }
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 15px;
    }
    .metric-title {
        color: #94A3B8;
        font-size: 14px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-value {
        color: #F8FAFC;
        font-size: 28px;
        font-weight: 700;
        margin-top: 5px;
    }
    .approved-badge {
        background: linear-gradient(135deg, #059669 0%, #10B981 100%);
        color: white;
        padding: 12px 24px;
        border-radius: 30px;
        font-size: 24px;
        font-weight: 800;
        text-align: center;
        letter-spacing: 1px;
        box-shadow: 0 0 20px rgba(16, 185, 129, 0.4);
        margin: 15px 0;
    }
    .rejected-badge {
        background: linear-gradient(135deg, #DC2626 0%, #EF4444 100%);
        color: white;
        padding: 12px 24px;
        border-radius: 30px;
        font-size: 24px;
        font-weight: 800;
        text-align: center;
        letter-spacing: 1px;
        box-shadow: 0 0 20px rgba(239, 68, 68, 0.4);
        margin: 15px 0;
    }
    .factor-positive {
        border-left: 4px solid #10B981;
        background: rgba(16, 185, 129, 0.1);
        padding: 10px 15px;
        border-radius: 4px;
        margin-bottom: 8px;
        font-size: 14px;
    }
    .factor-risk {
        border-left: 4px solid #EF4444;
        background: rgba(239, 68, 68, 0.1);
        padding: 10px 15px;
        border-radius: 4px;
        margin-bottom: 8px;
        font-size: 14px;
    }
    .hero-title {
        background: linear-gradient(90deg, #6366F1 0%, #A855F7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 38px;
        font-weight: 800;
        margin-bottom: 5px;
    }
    .hero-subtitle {
        color: #94A3B8;
        font-size: 16px;
        margin-bottom: 25px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Decision Engine
@st.cache_resource
def get_engine():
    return LoanDecisionEngine(models_dir='models')

try:
    engine = get_engine()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()

# Header Banner
st.markdown('<div class="hero-title">💳 Financial Credit & Loan Decision Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Automated Machine Learning Underwriting Engine trained on the German Credit Risk Dataset</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/isometric/100/bank-building.png", width=70)
    st.title("Underwriting Panel")
    st.markdown("---")
    
    st.subheader("🤖 Model Details")
    model_name = engine.metrics.get('best_model', 'RandomForest') if engine.metrics else "RandomForest"
    roc_auc = engine.metrics.get('metrics', {}).get('roc_auc', 0.82) if engine.metrics else 0.82
    accuracy = engine.metrics.get('metrics', {}).get('accuracy', 0.78) if engine.metrics else 0.78
    
    st.info(f"**Classifier**: {model_name}\n\n**ROC-AUC**: `{roc_auc:.4f}`\n\n**Accuracy**: `{accuracy * 100:.1f}%`")
    
    st.markdown("---")
    st.subheader("📚 Dataset Info")
    st.caption("Standard **German Credit Dataset** (1,000 observations). Features include age, employment, savings, checking balance, credit amount, loan duration, and housing status.")
    
    st.markdown("---")
    st.caption("🚀 Ready for Streamlit Cloud Deployment")

# Tabs Layout
tab1, tab2, tab3, tab4 = st.tabs([
    "⚡ Single Applicant Evaluation", 
    "📊 Batch Application Engine", 
    "📈 Model Analytics & XAI", 
    "🎛️ Scenario Simulator"
])

# ---------------------------------------------------------
# TAB 1: SINGLE APPLICANT INSTANT EVALUATION
# ---------------------------------------------------------
with tab1:
    st.subheader("Applicant Financial Profile")
    st.caption("Enter the loan applicant details below for real-time automated risk decisioning.")
    
    col_input1, col_input2, col_input3 = st.columns(3)
    
    with col_input1:
        age = st.slider("Applicant Age (Years)", min_value=18, max_value=85, value=35, help="Age of the credit applicant")
        sex = st.selectbox("Sex", options=['male', 'female'], index=0)
        job_map = {0: "Unskilled (Non-resident)", 1: "Unskilled (Resident)", 2: "Skilled Employee", 3: "Highly Skilled / Management"}
        job = st.selectbox("Job / Employment Level", options=[0, 1, 2, 3], format_func=lambda x: job_map[x], index=2)
        
    with col_input2:
        housing = st.selectbox("Housing Status", options=['own', 'rent', 'free'], index=0)
        saving_accounts = st.selectbox("Savings Account Balance", options=['little', 'moderate', 'quite rich', 'rich'], index=0)
        checking_account = st.selectbox("Checking Account Status", options=['little', 'moderate', 'rich'], index=1)

    with col_input3:
        credit_amount = st.number_input("Requested Credit Amount ($)", min_value=250, max_value=20000, value=4000, step=250)
        duration = st.slider("Loan Duration (Months)", min_value=6, max_value=72, value=24, step=6)
        purpose = st.selectbox("Loan Purpose", options=['car', 'furniture/equipment', 'radio/TV', 'domestic appliances', 'repairs', 'education', 'business', 'vacation/others'], index=0)

    st.markdown("---")
    
    if st.button("🚀 Evaluate Loan Application", type="primary", use_container_width=True):
        raw_applicant = {
            'Age': age,
            'Sex': sex,
            'Job': job,
            'Housing': housing,
            'Saving_accounts': saving_accounts,
            'Checking_account': checking_account,
            'Credit_amount': credit_amount,
            'Duration': duration,
            'Purpose': purpose
        }
        
        res = engine.evaluate_applicant(raw_applicant)
        
        col_res1, col_res2 = st.columns([1.2, 1])
        
        with col_res1:
            st.subheader("Decision & Risk Analysis")
            if res['is_approved']:
                st.markdown(f'<div class="approved-badge">✅ LOAN APPROVED</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="rejected-badge">❌ LOAN REJECTED</div>', unsafe_allow_html=True)
                
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(f'<div class="metric-card"><div class="metric-title">Approval Score</div><div class="metric-value">{res["approval_probability"]}%</div></div>', unsafe_allow_html=True)
            with m2:
                st.markdown(f'<div class="metric-card"><div class="metric-title">Credit Rating</div><div class="metric-value">{res["credit_grade"]}</div></div>', unsafe_allow_html=True)
            with m3:
                st.markdown(f'<div class="metric-card"><div class="metric-title">Suggested Rate</div><div class="metric-value">{res["recommended_interest_rate"]}%</div></div>', unsafe_allow_html=True)

            m4, m5 = st.columns(2)
            with m4:
                st.markdown(f'<div class="metric-card"><div class="metric-title">Max Safe Loan Cap</div><div class="metric-value">${res["max_safe_loan_amount"]:,.0f}</div></div>', unsafe_allow_html=True)
            with m5:
                st.markdown(f'<div class="metric-card"><div class="metric-title">Est. Monthly Payment</div><div class="metric-value">${res["monthly_installment"]:,.2f}</div></div>', unsafe_allow_html=True)

        with col_res2:
            st.subheader("Credit Risk Score Gauge")
            
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=res['risk_score'],
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Risk Score (0 - 100)", 'font': {'size': 18, 'color': '#F8FAFC'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#F8FAFC"},
                    'bar': {'color': "#6366F1"},
                    'steps': [
                        {'range': [0, 50], 'color': "rgba(239, 68, 68, 0.4)"},
                        {'range': [50, 75], 'color': "rgba(245, 158, 11, 0.4)"},
                        {'range': [75, 100], 'color': "rgba(16, 185, 129, 0.4)"}
                    ],
                    'threshold': {
                        'line': {'color': "white", 'width': 4},
                        'thickness': 0.75,
                        'value': res['risk_score']
                    }
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font={'color': "#F8FAFC"},
                height=260,
                margin=dict(l=20, r=20, t=30, b=20)
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        st.markdown("---")
        st.subheader("💡 Explainable AI (XAI) Risk Factors")
        col_f1, col_f2 = st.columns(2)
        
        with col_f1:
            st.markdown("##### 🟢 Top Positive Drivers")
            for factor in res['positive_factors']:
                st.markdown(f'<div class="factor-positive">✔ {factor}</div>', unsafe_allow_html=True)
                
        with col_f2:
            st.markdown("##### 🔴 Key Risk Drivers")
            for factor in res['risk_factors']:
                st.markdown(f'<div class="factor-risk">⚠ {factor}</div>', unsafe_allow_html=True)

        # Download Decision Summary
        cert_text = f"""==================================================
AUTOMATED LOAN DECISION CERTIFICATE
==================================================
Application Date: 2026-08-11
Decision Verdict: {res['status']}
Credit Rating Grade: {res['credit_grade']}
Approval Probability Score: {res['approval_probability']}%
Risk Score: {res['risk_score']} / 100

APPLICANT DETAILS:
- Age: {age}
- Sex: {sex}
- Housing: {housing}
- Credit Amount Requested: ${credit_amount:,.2f}
- Loan Duration: {duration} months
- Purpose: {purpose}

FINANCIAL RECOMMENDATIONS:
- Maximum Safe Loan Amount: ${res['max_safe_loan_amount']:,.2f}
- Recommended Interest Rate: {res['recommended_interest_rate']}% APR
- Monthly Installment: ${res['monthly_installment']:,.2f}

EXPLAINABLE AI FACTORS:
Positive Factors:
{chr(10).join(['- ' + f for f in res['positive_factors']])}

Risk Factors:
{chr(10).join(['- ' + f for f in res['risk_factors']])}
==================================================
"""
        st.download_button(
            label="📥 Download Formal Loan Decision Certificate",
            data=cert_text,
            file_name=f"Loan_Decision_{res['status']}_{age}yo.txt",
            mime="text/plain"
        )

# ---------------------------------------------------------
# TAB 2: BATCH APPLICATION PROCESSING
# ---------------------------------------------------------
with tab2:
    st.subheader("Batch Loan Application Processing")
    st.caption("Upload a CSV file containing multiple loan applicants, or process sample data from the German Credit Risk dataset.")
    
    uploaded_file = st.file_uploader("Upload Applicants CSV File", type=["csv"])
    
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
    else:
        st.info("ℹ️ No file uploaded. You can run automated evaluation on sample dataset batch below.")
        if os.path.exists("data/german_credit_data.csv"):
            batch_df = pd.read_csv("data/german_credit_data.csv").head(50)
        else:
            batch_df = generate_german_credit_dataset("data/german_credit_data.csv").head(50)
            
    if st.button("⚡ Process Batch Applications", type="primary"):
        results_list = []
        for idx, row in batch_df.iterrows():
            raw_input = {
                'Age': row.get('Age', 30),
                'Sex': row.get('Sex', 'male'),
                'Job': row.get('Job', 2),
                'Housing': row.get('Housing', 'own'),
                'Saving_accounts': row.get('Saving_accounts', 'little'),
                'Checking_account': row.get('Checking_account', 'little'),
                'Credit_amount': row.get('Credit_amount', 3000),
                'Duration': row.get('Duration', 24),
                'Purpose': row.get('Purpose', 'car')
            }
            eval_res = engine.evaluate_applicant(raw_input)
            results_list.append({
                'Applicant_ID': row.get('Applicant_ID', f"APP-{1000+idx}"),
                'Age': raw_input['Age'],
                'Sex': raw_input['Sex'],
                'Credit_Amount': raw_input['Credit_amount'],
                'Duration': raw_input['Duration'],
                'Decision': eval_res['status'],
                'Approval_Probability_%': eval_res['approval_probability'],
                'Risk_Score': eval_res['risk_score'],
                'Credit_Grade': eval_res['credit_grade'],
                'Rec_Interest_Rate_%': eval_res['recommended_interest_rate']
            })
            
        res_df = pd.DataFrame(results_list)
        
        # Summary KPIs
        total_apps = len(res_df)
        approved_apps = (res_df['Decision'] == 'APPROVED').sum()
        rejected_apps = total_apps - approved_apps
        approval_rate = round((approved_apps / total_apps) * 100, 1)
        avg_score = round(res_df['Risk_Score'].mean(), 1)
        
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        with kpi1:
            st.metric("Total Processed", total_apps)
        with kpi2:
            st.metric("Approved", approved_apps, f"{approval_rate}% Rate")
        with kpi3:
            st.metric("Rejected", rejected_apps)
        with kpi4:
            st.metric("Avg Risk Score", avg_score)
            
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            fig_pie = px.pie(
                res_df, names='Decision', title="Approval vs Rejection Ratio",
                color='Decision', color_discrete_map={'APPROVED': '#10B981', 'REJECTED': '#EF4444'},
                hole=0.4
            )
            fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white')
            st.plotly_chart(fig_pie, use_container_width=True)
            
        with col_b2:
            fig_hist = px.histogram(
                res_df, x='Risk_Score', color='Decision',
                title="Risk Score Distribution", nbins=15,
                color_discrete_map={'APPROVED': '#10B981', 'REJECTED': '#EF4444'}
            )
            fig_hist.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white')
            st.plotly_chart(fig_hist, use_container_width=True)
            
        st.subheader("Detailed Batch Results Table")
        st.dataframe(res_df, use_container_width=True)
        
        csv_data = res_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Batch Decision Results (CSV)",
            data=csv_data,
            file_name="Batch_Loan_Decisions.csv",
            mime="text/csv"
        )

# ---------------------------------------------------------
# TAB 3: MODEL ANALYTICS & EXPLAINABILITY HUB
# ---------------------------------------------------------
with tab3:
    st.subheader("Model Performance & Feature Attribution")
    
    if engine.metrics:
        m_dict = engine.metrics.get('metrics', {})
        
        col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
        col_m1.metric("ROC-AUC Score", f"{m_dict.get('roc_auc', 0.82):.4f}")
        col_m2.metric("Accuracy", f"{m_dict.get('accuracy', 0.78)*100:.1f}%")
        col_m3.metric("Precision", f"{m_dict.get('precision', 0.75):.4f}")
        col_m4.metric("Recall", f"{m_dict.get('recall', 0.80):.4f}")
        col_m5.metric("F1 Score", f"{m_dict.get('f1_score', 0.77):.4f}")
        
        st.markdown("---")
        
        col_graph1, col_graph2 = st.columns(2)
        
        with col_graph1:
            st.subheader("Feature Importance Distribution")
            f_imp = engine.metrics.get('feature_importance', {})
            if f_imp:
                imp_df = pd.DataFrame({
                    'Feature': list(f_imp.keys()),
                    'Importance': list(f_imp.values())
                }).sort_values(by='Importance', ascending=True)
                
                fig_imp = px.bar(
                    imp_df, x='Importance', y='Feature', orientation='h',
                    title="Model Feature Weight Importance",
                    color='Importance', color_continuous_scale='Viridis'
                )
                fig_imp.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white', height=400)
                st.plotly_chart(fig_imp, use_container_width=True)
                
        with col_graph2:
            st.subheader("Confusion Matrix")
            cm = m_dict.get('confusion_matrix', [[20, 10], [5, 65]])
            fig_cm = px.imshow(
                cm, text_auto=True,
                labels=dict(x="Predicted Label", y="True Label"),
                x=['Bad (Rejected)', 'Good (Approved)'],
                y=['Bad (Rejected)', 'Good (Approved)'],
                color_continuous_scale='Blues', title="Validation Confusion Matrix"
            )
            fig_cm.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white', height=400)
            st.plotly_chart(fig_cm, use_container_width=True)
    else:
        st.info("No training metrics JSON found. Please run model training.")

# ---------------------------------------------------------
# TAB 4: SCENARIO SIMULATOR
# ---------------------------------------------------------
with tab4:
    st.subheader("Interactive Stress Testing & Scenario Simulator")
    st.caption("Adjust key financial parameters dynamically to simulate how applicant changes impact loan approval odds.")
    
    col_sim_left, col_sim_right = st.columns(2)
    
    with col_sim_left:
        st.markdown("### ⚙️ Baseline Profile")
        b_age = st.slider("Baseline Age", 18, 75, 30, key="b_age")
        b_housing = st.selectbox("Baseline Housing", ['own', 'rent', 'free'], index=1, key="b_house")
        b_savings = st.selectbox("Baseline Savings", ['little', 'moderate', 'quite rich', 'rich'], index=0, key="b_save")
        b_amount = st.number_input("Baseline Credit Amount ($)", 500, 15000, 6000, key="b_amt")
        b_duration = st.slider("Baseline Duration (Months)", 6, 72, 36, key="b_dur")
        
    with col_sim_right:
        st.markdown("### 🔮 Adjusted Scenario Profile")
        s_age = st.slider("Adjusted Age", 18, 75, b_age, key="s_age")
        s_housing = st.selectbox("Adjusted Housing", ['own', 'rent', 'free'], index=0, key="s_house")
        s_savings = st.selectbox("Adjusted Savings", ['little', 'moderate', 'quite rich', 'rich'], index=3, key="s_save")
        s_amount = st.number_input("Adjusted Credit Amount ($)", 500, 15000, 4000, key="s_amt")
        s_duration = st.slider("Adjusted Duration (Months)", 6, 72, 18, key="s_dur")

    if st.button("🔄 Run Scenario Comparison", type="primary"):
        base_res = engine.evaluate_applicant({
            'Age': b_age, 'Sex': 'male', 'Job': 2, 'Housing': b_housing,
            'Saving_accounts': b_savings, 'Checking_account': 'little',
            'Credit_amount': b_amount, 'Duration': b_duration, 'Purpose': 'car'
        })
        
        scen_res = engine.evaluate_applicant({
            'Age': s_age, 'Sex': 'male', 'Job': 2, 'Housing': s_housing,
            'Saving_accounts': s_savings, 'Checking_account': 'moderate',
            'Credit_amount': s_amount, 'Duration': s_duration, 'Purpose': 'car'
        })
        
        st.markdown("---")
        comp1, comp2 = st.columns(2)
        
        with comp1:
            st.markdown("#### Baseline Outcome")
            st.metric("Status", base_res['status'])
            st.metric("Approval Prob.", f"{base_res['approval_probability']}%")
            st.metric("Risk Score", base_res['risk_score'])
            st.metric("Interest Rate", f"{base_res['recommended_interest_rate']}%")
            
        with comp2:
            st.markdown("#### Adjusted Scenario Outcome")
            delta_prob = round(scen_res['approval_probability'] - base_res['approval_probability'], 2)
            delta_rate = round(scen_res['recommended_interest_rate'] - base_res['recommended_interest_rate'], 2)
            
            st.metric("Status", scen_res['status'])
            st.metric("Approval Prob.", f"{scen_res['approval_probability']}%", delta=f"{delta_prob}%")
            st.metric("Risk Score", scen_res['risk_score'], delta=f"{scen_res['risk_score'] - base_res['risk_score']}")
            st.metric("Interest Rate", f"{scen_res['recommended_interest_rate']}%", delta=f"{delta_rate}%", delta_color="inverse")
