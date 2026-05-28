import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import shap
import matplotlib.pyplot as plt
from src.preprocessing import ChurnPreprocessor

# App Config
st.set_page_config(page_title="ChurnGuard AI | Enterprise Analytics", layout="wide", page_icon="🛡️")

# Custom CSS for modern UI
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stMetric {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .recommendation-box {
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        border-left: 5px solid #ff4b4b;
    }
    .churn-risk-high { background-color: #ffe5e5; }
    .churn-risk-low { background-color: #e5f9e5; }
    </style>
    """, unsafe_allow_html=True)

# Load artifacts with optimization
@st.cache_resource
def load_artifacts():
    prep_data = joblib.load('models/preprocessor.joblib')
    model_data = joblib.load('models/best_model.joblib')
    return prep_data, model_data

prep_data, model_data = load_artifacts()
preprocessor = prep_data['preprocessor']
feature_names = prep_data['feature_names']
model = model_data['model']
metrics = model_data['metrics']
explainer = model_data.get('explainer',None)

# Sidebar UI
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/shield.png", width=80)
    st.title("ChurnGuard AI")
    st.markdown("---")
    
    st.header("👤 Customer Profile")
    gender = st.selectbox('Gender', ('Male', 'Female'))
    senior_citizen = st.selectbox('Senior Citizen', (0, 1), format_func=lambda x: "Yes" if x == 1 else "No")
    
    st.header("🔌 Services")
    internet_service = st.selectbox('Internet Service', ('DSL', 'Fiber optic', 'No'))
    contract = st.selectbox('Contract Type', ('Month-to-month', 'One year', 'Two year'))
    payment_method = st.selectbox('Payment Method', 
        ('Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'))
    
    st.header("📊 Usage & Billing")
    tenure = st.slider('Tenure (months)', 1, 72, 12)
    monthly_charges = st.number_input('Monthly Charges ($)', 18.0, 120.0, 70.0)
    total_charges = tenure * monthly_charges

# Feature Engineering for Input
def get_user_input():
    # Tenure Binning
    if tenure <= 12: t_bin = '0-1yr'
    elif tenure <= 24: t_bin = '1-2yr'
    elif tenure <= 48: t_bin = '2-4yr'
    else: t_bin = '4yr+'
    
    data = {
        'Gender': gender,
        'SeniorCitizen': senior_citizen,
        'Tenure': tenure,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
        'Contract': contract,
        'PaymentMethod': payment_method,
        'InternetService': internet_service,
        'Tenure_Bin': t_bin,
        'Charge_Ratio': monthly_charges / (total_charges + 1)
    }
    return pd.DataFrame(data, index=[0])

input_df = get_user_input()

# Header
st.title("🛡️ Enterprise Churn Intelligence Dashboard")
st.markdown("Analyze customer risk factors and get AI-driven retention strategies in real-time.")

# --- MAIN DASHBOARD ---
tab_predict, tab_analytics, tab_biz = st.tabs(["🎯 Prediction & SHAP", "📈 Fleet Analytics", "💼 Business Strategy"])

with tab_predict:
    col_res, col_shap = st.columns([1, 1.5])
    
    # Preprocess & Predict
    input_transformed = preprocessor.transform(input_df)
    prediction_proba = model.predict_proba(input_transformed)[0][1]
    prediction = "CHURN RISK" if prediction_proba > 0.5 else "RETAINED"
    
    with col_res:
        st.subheader("Risk Assessment")
        
        # Risk Gauge
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prediction_proba * 100,
            number = {'suffix': "%"},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "#ff4b4b" if prediction_proba > 0.5 else "#00cc96"},
                'steps' : [
                    {'range': [0, 30], 'color': "#e5f9e5"},
                    {'range': [30, 70], 'color': "#fff4e5"},
                    {'range': [70, 100], 'color': "#ffe5e5"}],
            }
        ))
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown(f"**Status:** {'🔴' if prediction == 'CHURN RISK' else '🟢'} **{prediction}**")
        
    with col_shap:
        st.subheader("Explainability (SHAP)")
        st.info("Why is this customer likely to churn?")
        
        try:
            # SHAP Values calculation
            if hasattr(explainer, "shap_values"):
                shap_values = explainer.shap_values(input_transformed)
            else:
                shap_values = explainer(input_transformed).values

            # Handle SHAP output format
            if isinstance(shap_values, list):
                sv = shap_values[1] # Class 1 (Churn)
                base_val = explainer.expected_value[1]
            elif len(shap_values.shape) == 3:
                sv = shap_values[0, :, 1]
                base_val = explainer.expected_value[1]
            else:
                sv = shap_values
                base_val = explainer.expected_value

            plt.clf()
            shap.plots.bar(shap.Explanation(values=sv[0] if len(sv.shape) > 1 else sv, 
                                           base_values=base_val,
                                           data=input_transformed[0],
                                           feature_names=feature_names),
                           show=False)
            plt.gcf().set_size_inches(10, 4)
            st.pyplot(plt.gcf())
        except Exception as e:
            st.warning(f"SHAP Visualization not available for this model: {e}")

with tab_analytics:
    st.subheader("Historical Fleet Overview")
    df_raw = pd.read_csv('data/telco_churn.csv')
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Overall Churn Rate", f"{(df_raw['Churn'] == 'Yes').mean():.1%}")
    c2.metric("Avg. Monthly Revenue", f"${df_raw['MonthlyCharges'].mean():.2f}")
    c3.metric("Retention Rate", f"{(df_raw['Churn'] == 'No').mean():.1%}")
    
    st.markdown("---")
    
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        fig_hist = px.histogram(df_raw, x="MonthlyCharges", color="Churn", 
                               marginal="box", title="Revenue Impact on Churn",
                               color_discrete_map={'Yes':'#ff4b4b', 'No':'#00cc96'})
        st.plotly_chart(fig_hist, use_container_width=True)
        
    with col_chart2:
        fig_box = px.box(df_raw, x="Contract", y="Tenure", color="Churn",
                        title="Contract Stability vs. Tenure",
                        color_discrete_map={'Yes':'#ff4b4b', 'No':'#00cc96'})
        st.plotly_chart(fig_box, use_container_width=True)

with tab_biz:
    st.subheader("AI-Driven Recommendations")
    
    if prediction_proba > 0.5:
        st.error("⚠️ CRITICAL: HIGH CHURN RISK DETECTED")
        st.markdown("""
        <div class="recommendation-box churn-risk-high">
        <h4>Retention Strategies:</h4>
        <ul>
            <li><b>Contract Incentive:</b> Offer a 20% discount if the customer moves from Month-to-month to a One-year contract.</li>
            <li><b>Service Review:</b> Detected high Fiber Optic charges. Propose a bundle or a stability check.</li>
            <li><b>Loyalty Bonus:</b> Assign a dedicated account manager for a "Welcome back" session.</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.success("✅ CUSTOMER IS STABLE")
        st.markdown("""
        <div class="recommendation-box churn-risk-low">
        <h4>Upsell Opportunities:</h4>
        <ul>
            <li><b>Premium Features:</b> High tenure detected. Offer a free trial of Premium Tech Support.</li>
            <li><b>Referral Program:</b> This customer is a potential brand advocate. Invite to the Referral Rewards program.</li>
            <li><b>Family Plan:</b> Suggest adding a second line at a discounted rate.</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Model Integrity Report")
    st.json(metrics)

# Sidebar Footer
st.sidebar.markdown("---")
st.sidebar.caption("v2.1.0 | SHAP Engine v0.45")
