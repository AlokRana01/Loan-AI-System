# 🏦 AI Loan Risk System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/XGBoost-EC6A12?style=for-the-badge&logo=xgboost&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/SHAP-Explainable%20AI-8A2BE2?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge"/>
</p>

> An intelligent, end-to-end machine learning system for loan approval prediction with SHAP explainability, risk profiling, and automated PDF report generation — all wrapped in a stunning Streamlit dashboard.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Demo](#-demo)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Feature Engineering](#-feature-engineering)
- [Model Architecture](#-model-architecture)
- [Installation](#-installation)
- [Usage](#-usage)
- [Dashboard Tabs](#-dashboard-tabs)
- [PDF Report](#-pdf-report)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)

---

## 🧠 Overview

The **AI Loan Risk System** is a production-ready machine learning application that predicts whether a loan application should be **Approved** or **Rejected** based on applicant financial data. It uses a fine-tuned **XGBoost Classifier** trained on real-world-style loan data, and provides:

- ✅ Instant loan **approval / rejection** prediction
- 📊 **Confidence score** and **risk level** (Low / Medium / High)
- 🔍 **SHAP-based explainability** — understand why a decision was made
- 📄 Automated **PDF report generation** with applicant details
- 📈 **Live model performance metrics** on the full dataset

---

## ✨ Features

| Feature | Description |
|---|---|
| 🤖 **ML Prediction** | XGBoost classifier with 15 engineered features |
| 🎯 **Risk Profiling** | Low / Medium / High risk classification based on approval probability |
| 🔐 **CIBIL Override** | Automatic High Risk flag if CIBIL score < 600 |
| 📊 **SHAP Explainability** | Interactive bar chart showing feature-level impact on decision |
| 📄 **PDF Reports** | One-click premium report with applicant data + SHAP chart |
| 📈 **Model Metrics** | Accuracy, R² Score, RMSE shown on full dataset |
| 🖥️ **Interactive UI** | Clean, professional Streamlit dashboard with multi-tab layout |

---

## 🗂️ Project Structure

```
Loan prediction/
│
├── app.py                   # Main Streamlit dashboard (Tab 1: Prediction, Tab 2: Metrics)
├── clean_data.py            # Data cleaning & preprocessing script
├── requirements.txt         # Python dependencies
│
├── src/
│   ├── train_model.py       # Model training pipeline (XGBoost + feature engineering)
│   ├── predict.py           # Standalone prediction module
│   └── utils.py             # Utility functions (prediction history logging)
│
├── data/
│   ├── loan_approval_dataset.csv   # Raw dataset
│   └── cleaned_loan_data.csv       # Cleaned & preprocessed dataset
│
├── models/
│   ├── loan_model.pkl       # Trained XGBoost model
│   └── scaler.pkl           # Fitted StandardScaler
│
└── report/
    └── loan_report.pdf      # Auto-generated PDF reports (created at runtime)
```

---

## 📊 Dataset

- **Source**: Loan Approval Dataset (CSV)
- **Raw file**: `data/loan_approval_dataset.csv`
- **Cleaned file**: `data/cleaned_loan_data.csv`
- **Total records**: ~4,269 applicants
- **Target column**: `loan_status` → `1` (Approved) / `0` (Rejected)

### Raw Input Columns

| Column | Description |
|---|---|
| `no_of_dependents` | Number of dependents |
| `education` | Graduate / Not Graduate |
| `self_employed` | Yes / No |
| `income_annum` | Annual income (₹) |
| `loan_amount` | Requested loan amount (₹) |
| `loan_term` | Loan term in months |
| `cibil_score` | Credit score (300–900) |
| `residential_assets_value` | Value of residential property |
| `commercial_assets_value` | Value of commercial property |
| `luxury_assets_value` | Value of luxury assets |
| `bank_asset_value` | Bank asset value |

---

## ⚙️ Feature Engineering

Four derived features are computed during both training and inference to enrich the model:

| Engineered Feature | Formula |
|---|---|
| `total_assets` | `residential + commercial + luxury + bank` |
| `loan_income_ratio` | `loan_amount / (income_annum + 1)` |
| `asset_to_loan_ratio` | `total_assets / (loan_amount + 1)` |
| `income_per_dependent` | `income_annum / (no_of_dependents + 1)` |

> **Total features fed to the model: 15**

---

## 🤖 Model Architecture

```
Algorithm      : XGBoost Classifier
Estimators     : 500 trees
Learning Rate  : 0.05
Max Depth      : 7
Subsample      : 0.9
Col Sample     : 0.9
Eval Metric    : Log Loss
Train/Test     : 80% / 20% (Stratified Split)
Scaler         : StandardScaler
```

### Training Pipeline (`src/train_model.py`)

```
Raw CSV → Clean columns → Encode categoricals → Fill missing values
       → Feature Engineering → StandardScaler → XGBClassifier
       → Evaluate (Accuracy, ROC-AUC, Confusion Matrix)
       → Save model (models/loan_model.pkl) & scaler (models/scaler.pkl)
```

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/alokrana01/loan-ai-system
cd loan-ai-system
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note**: Also install the following packages not listed in `requirements.txt`:
> ```bash
> pip install shap plotly reportlab xgboost kaleido
> ```

### 3. Prepare the data

```bash
python clean_data.py
```

### 4. Train the model

```bash
python src/train_model.py
```

### 5. Launch the dashboard

```bash
streamlit run app.py
```



### Tab 1 — Prediction

1. Fill in the applicant's details using the input fields:
   - **Income**, **Loan Amount**, **Loan Term**
   - **CIBIL Score**, **Dependents**
   - **Residential / Commercial / Luxury / Bank Assets**
   - **Education** & **Self-Employed** status
2. Results are shown **instantly** — no button needed.
3. Click **📄 Download Premium Report** to generate and download a PDF.

### Tab 2 — Model Accuracy

- View **Accuracy**, **R² Score**, and **RMSE** computed on the full dataset.
- A progress bar visually represents the model accuracy.

---

## 📊 Dashboard Tabs

### 📊 Tab 1 — Prediction Panel

| Section | Details |
|---|---|
| Input Panel | 3-column layout for all applicant features |
| Live Prediction | Approved ✅ or Rejected ❌ with confidence % |
| Risk Level | Low Risk / Medium Risk / High Risk / High Risk (CIBIL Override) |
| SHAP Chart | Horizontal bar chart showing each feature's impact |
| PDF Download | One-click generation of premium PDF report |

### 📈 Tab 2 — Model Performance

| Metric | Description |
|---|---|
| Accuracy | % of correct predictions on full dataset |
| R² Score | Goodness of fit (closer to 1.0 = better) |
| RMSE | Root Mean Squared Error |

---

## 📄 PDF Report

The generated PDF report (`report/loan_report.pdf`) includes:

- ✅ **Loan Decision** (Approved / Rejected)
- 📊 **Confidence** percentage
- ⚠️ **Risk Level**
- 📋 **Applicant Details Table** (income, loan amount, CIBIL, etc.)
- 📈 **SHAP Feature Impact Chart** embedded as image
- Built using **ReportLab**

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| **Python 3.8+** | Core language |
| **Streamlit** | Interactive dashboard UI |
| **XGBoost** | Classification model |
| **scikit-learn** | Preprocessing, metrics, train/test split |
| **SHAP** | Model explainability |
| **Plotly Express** | Interactive SHAP bar chart |
| **ReportLab** | PDF generation |
| **Pandas / NumPy** | Data manipulation |
| **Joblib** | Model serialization |
| **Kaleido** | Plotly chart export for PDF embedding |

---

## 🔮 Future Improvements

- [ ] Add prediction history tracking and analytics tab
- [ ] Integrate with a database (SQLite / PostgreSQL) for audit logs
- [ ] Add loan EMI calculator and affordability checker
- [ ] Support batch predictions via CSV upload
- [ ] Deploy to **Streamlit Cloud** / **Hugging Face Spaces**
- [ ] Add LIME explainability as an alternative to SHAP
- [ ] Improve UI with custom CSS themes

---

## 👨‍💻 Author

**Alok Rana**

> Built with ❤️ using Python, XGBoost, SHAP & Streamlit.

---

## 📜 License

This project is licensed under the **MIT License** — feel free to use, modify, and distribute with attribution.

---

<p align="center">⭐ If you found this project useful, consider giving it a star!</p>
