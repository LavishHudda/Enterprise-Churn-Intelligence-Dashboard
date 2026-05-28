# 📞 Telco Customer Churn Prediction & Analytics

An end-to-end, production-ready machine learning project designed to predict customer churn for a telecom company. This project features a modular architecture, hyperparameter-tuned models, and a professional Streamlit dashboard for real-time predictions and business intelligence.

## 🚀 Project Overview
Customer churn (the rate at which customers stop doing business with an entity) is a critical metric for telecom companies. This project provides:
- **Predictive Modeling**: High-accuracy classification models (Random Forest, Logistic Regression).
- **Explainable AI (XAI)**: Integrated **SHAP (SHapley Additive exPlanations)** to explain individual predictions, making the "black box" model transparent.
- **Advanced Feature Engineering**: Engineered features like `Charge_Ratio`, `Tenure_Bins`, and `Service_Count` to boost model sensitivity.
- **Enterprise Dashboard**: A modern Streamlit interface with custom CSS, real-time risk assessment, and actionable business strategies.
- **Business Recommendations**: Automated retention strategies based on customer risk profiles.

## 📁 Project Structure
```text
├── data/               # Raw and processed datasets
├── models/             # Saved model artifacts (joblib)
├── notebooks/          # EDA plots and experiments
├── src/                # Modular source code
│   ├── data_loader.py  # Synthetic data generation/loading
│   ├── preprocessing.py# Transformation pipeline
│   ├── eda.py          # Visualization scripts
│   └── model_trainer.py# Model training & tuning
├── app.py              # Streamlit dashboard
├── requirements.txt    # Project dependencies
└── README.md           # Documentation
```

## 🛠️ Setup & Installation
1. **Clone the repository**:
   ```bash
   git clone <repo-url>
   cd customer-churn-prediction
   ```
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Generate Data & Train Models**:
   ```bash
   python src/data_loader.py
   python src/preprocessing.py
   python src/model_trainer.py
   ```
4. **Run the Dashboard**:
   ```bash
   streamlit run app.py
   ```

## 📊 Key Insights
- **Contract Type**: Customers with "Month-to-month" contracts show significantly higher churn rates.
- **Tenure**: New customers (tenure < 12 months) are at the highest risk of leaving.
- **Service Type**: Fiber optic users experience higher churn, possibly due to pricing or service issues.

## 🧠 Interview Questions & Answers

### 1. How did you handle the class imbalance in this project?
**Answer**: In the synthetic data generation, I ensured a realistic distribution. For the modeling phase, I used stratified splitting to maintain class ratios in train/test sets. In a real-world scenario with severe imbalance, I would use techniques like SMOTE (Synthetic Minority Over-sampling Technique) or adjust the `class_weight` parameter in Random Forest/Logistic Regression.

### 2. Why did you choose Random Forest over Logistic Regression?
**Answer**: While Logistic Regression provides great interpretability, Random Forest often captures non-linear relationships and interactions between features (e.g., how tenure interacts with contract type) more effectively. In this project, Random Forest typically yields a higher F1-Score and ROC-AUC.

### 3. What is the business value of a Churn Probability score vs. a binary 0/1 prediction?
**Answer**: A probability score allows the marketing team to prioritize interventions. For example, customers with a 90% churn probability might get a high-value retention offer, while those at 60% might get a simple feedback survey. It enables more granular resource allocation.

### 4. How would you deploy this model in a real production environment?
**Answer**: I would wrap the prediction logic in a FastAPI or Flask microservice, containerize it using Docker, and deploy it to a cloud platform like AWS (SageMaker/ECS) or GCP. For this project, I've provided a Streamlit app which can be easily deployed to Streamlit Cloud or HuggingFace Spaces for demonstration.

### 5. What features were most important for your model?
**Answer**: Based on feature importance and SHAP analysis, **Tenure**, **MonthlyCharges**, and **Contract Type** (specifically Month-to-month) were the primary drivers. SHAP further revealed that high monthly charges positively correlate with churn risk, while longer tenure significantly protects against it.

### 6. Why did you include SHAP values in your dashboard?
**Answer**: In enterprise environments, stakeholders need to trust model predictions. SHAP provides local interpretability, showing exactly *which* features pushed a specific customer toward a churn prediction. This allows customer success teams to tailor their conversations (e.g., if a customer is churning due to high charges, offer a discount; if it's due to service type, offer a technical upgrade).

---
Developed with ❤️ by [Senior Data Scientist]
