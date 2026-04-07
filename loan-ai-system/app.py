import streamlit as st
import numpy as np
import pandas as pd
import joblib
import shap
import plotly.express as px
import io
import os

from sklearn.metrics import accuracy_score, r2_score, mean_squared_error

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

# ---------------- LOAD ----------------
model = joblib.load("models/loan_model.pkl")
scaler = joblib.load("models/scaler.pkl")

st.set_page_config(page_title="Loan AI Pro", layout="wide")

st.title("🏦 AI Loan Risk System")

tab1, tab2 = st.tabs(["📊 Prediction", "📈 Model Accuracy"])

# =========================
# TAB 1 - PREDICTION
# =========================
with tab1:

    col1, col2, col3 = st.columns(3)

    with col1:
        dependents = st.number_input("Dependents", 0, 5, value=2)
        income = st.number_input("Income", value=800000)
        loan_amount = st.number_input("Loan Amount", value=200000)

    with col2:
        loan_term = st.number_input("Loan Term (Months)", value=60)
        cibil = st.number_input("CIBIL Score (Prefer 700 – 900)", 300, 900, value=750)

    with col3:
        res = st.number_input("Residential Assets", value=300000)
        com = st.number_input("Commercial Assets", value=100000)
        bank = st.number_input("Bank Assets", value=150000)

    lux = st.number_input("Luxury Assets", value=50000)

    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_emp = st.selectbox("Self Employed", ["No", "Yes"])

    education = 1 if education == "Graduate" else 0
    self_emp = 1 if self_emp == "Yes" else 0

    # ---------------- FEATURES ----------------
    total_assets = res + com + lux + bank
    loan_income_ratio = loan_amount / (income + 1)
    asset_to_loan_ratio = total_assets / (loan_amount + 1)
    income_per_dep = income / (dependents + 1)

    features = [
        dependents, education, self_emp, income, loan_amount,
        loan_term, cibil, res, com, lux, bank,
        total_assets, loan_income_ratio, asset_to_loan_ratio, income_per_dep
    ]

    # ---------------- PREDICT ----------------
    scaled = scaler.transform([features])
    pred = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0][1]

    # ---------------- RISK ----------------
    if prob > 0.8:
        risk = "Low Risk"
    elif prob > 0.5:
        risk = "Medium Risk"
    else:
        risk = "High Risk"

    if cibil < 600:
        risk = "High Risk (Low CIBIL Override)"
        pred = 0

    # ---------------- RESULT ----------------
    st.markdown("---")
    st.subheader("📊 Result")

    if pred == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

    st.metric("Confidence", f"{prob*100:.2f}%")
    st.info(f"Risk Level: {risk}")

    # ---------------- SHAP ----------------
    explainer = shap.Explainer(model)
    shap_values = explainer(scaled)

    feature_names = [
        "Dependents","Education","SelfEmployed","Income",
        "LoanAmt","LoanTerm","CIBIL",
        "Residential","Commercial","Luxury","Bank",
        "TotalAssets","Loan/Income","Asset/Loan","Income/Dep"
    ]

    shap_df = pd.DataFrame({
        "Feature": feature_names,
        "Impact": shap_values.values[0]
    }).sort_values(by="Impact")

    st.subheader("📊 Decision Explanation")

    fig = px.bar(
        shap_df,
        x="Impact",
        y="Feature",
        orientation="h",
        title="Feature Impact on Loan Decision"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ---------------- PDF GENERATION ----------------
    def generate_pdf():
        os.makedirs("report", exist_ok=True)
        file_path = "report/loan_report.pdf"
        styles = getSampleStyleSheet()
        doc = SimpleDocTemplate(file_path)

        content = []

        content.append(Paragraph("AI Loan Assessment Report", styles["Title"]))
        content.append(Spacer(1, 15))

        summary_data = [
            ["Field", "Value"],
            ["Prediction", "Approved" if pred == 1 else "Rejected"],
            ["Confidence", f"{prob*100:.2f}%"],
            ["Risk Level", risk],
        ]

        table = Table(summary_data)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.grey),
            ("TEXTCOLOR",(0,0),(-1,0),colors.white),
            ("GRID",(0,0),(-1,-1),1,colors.black)
        ]))

        content.append(table)
        content.append(Spacer(1, 20))

        applicant_data = [
            ["Feature", "Value"],
            ["Income", income],
            ["Loan Amount", loan_amount],
            ["Loan Term", loan_term],
            ["CIBIL Score", cibil],
            ["Dependents", dependents],
        ]

        table2 = Table(applicant_data)
        table2.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.lightblue),
            ("GRID",(0,0),(-1,-1),1,colors.black)
        ]))

        content.append(Paragraph("Applicant Details", styles["Heading2"]))
        content.append(table2)
        content.append(Spacer(1, 20))

        content.append(Paragraph(
            "This report is generated using an AI model. Feature impact is shown below.",
            styles["Normal"]
        ))
        content.append(Spacer(1, 10))

        buffer = io.BytesIO()
        fig.write_image(buffer, format="png")
        buffer.seek(0)

        content.append(Image(buffer, width=450, height=300))

        doc.build(content)
        return file_path

    if st.button("📄 Download Premium Report"):
        pdf_path = generate_pdf()

        with open(pdf_path, "rb") as f:
            st.download_button(
                "⬇️ Download PDF",
                f,
                file_name="Loan_Report.pdf",
                mime="application/pdf"
            )

# =========================
# TAB 2 - MODEL ACCURACY
# =========================
with tab2:

    st.subheader("📈 Model Performance Metrics")

    try:
        df = pd.read_csv("data/cleaned_loan_data.csv")

        # Target column
        y = df["loan_status"]

        # Feature engineering (same as Tab 1)
        df["education"]    = df["education"].astype(str).str.strip().str.lower().map({"graduate": 1, "not graduate": 0}).fillna(0).astype(int)
        df["self_employed"] = df["self_employed"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0}).fillna(0).astype(int)

        df["total_assets"]       = df["residential_assets_value"] + df["commercial_assets_value"] + df["luxury_assets_value"] + df["bank_asset_value"]
        df["loan_income_ratio"]  = df["loan_amount"] / (df["income_annum"] + 1)
        df["asset_to_loan_ratio"] = df["total_assets"] / (df["loan_amount"] + 1)
        df["income_per_dependent"] = df["income_annum"] / (df["no_of_dependents"] + 1)

        feature_cols = [
            "no_of_dependents", "education", "self_employed", "income_annum",
            "loan_amount", "loan_term", "cibil_score",
            "residential_assets_value", "commercial_assets_value",
            "luxury_assets_value", "bank_asset_value",
            "total_assets", "loan_income_ratio", "asset_to_loan_ratio", "income_per_dependent"
        ]

        X = df[feature_cols]
        X_scaled = scaler.transform(X)
        y_pred = model.predict(X_scaled)

        acc  = accuracy_score(y, y_pred)
        r2   = r2_score(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Accuracy", f"{acc*100:.2f}%")
        col_b.metric("R² Score", f"{r2:.3f}")
        col_c.metric("RMSE", f"{rmse:.2f}")

        st.progress(float(acc))

        st.info("Metrics are calculated using full dataset evaluation.")

    except Exception as e:
        st.error("Dataset not found or error in evaluation.")
        st.code(str(e))