import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    confusion_matrix
)
from xgboost import XGBClassifier

# ---------------- LOAD DATA ----------------
df = pd.read_csv("data/cleaned_loan_data.csv")

print("✅ Dataset Loaded:", df.shape)

# ---------------- CLEAN COLUMN NAMES ----------------
df.columns = df.columns.str.strip().str.lower()

# ---------------- REMOVE UNWANTED COLUMN ----------------
if "loan_id" in df.columns:
    df.drop("loan_id", axis=1, inplace=True)

# ---------------- TARGET FIX ----------------
df["loan_status"] = pd.to_numeric(df["loan_status"], errors="coerce")
df = df[df["loan_status"].notna()]
df["loan_status"] = df["loan_status"].astype(int)

print("🎯 Target Values:", df["loan_status"].unique())

# ---------------- ENCODE CATEGORICAL ----------------
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].astype("category").cat.codes

# ---------------- HANDLE MISSING VALUES ----------------
df = df.apply(lambda col: col.fillna(col.median()))

# ---------------- FEATURE ENGINEERING ----------------
df["total_assets"] = (
    df["residential_assets_value"] +
    df["commercial_assets_value"] +
    df["luxury_assets_value"] +
    df["bank_asset_value"]
)

df["loan_income_ratio"] = df["loan_amount"] / (df["income_annum"] + 1)
df["asset_to_loan_ratio"] = df["total_assets"] / (df["loan_amount"] + 1)
df["income_per_dependent"] = df["income_annum"] / (df["no_of_dependents"] + 1)

# Replace infinite values
df.replace([np.inf, -np.inf], 0, inplace=True)

# ---------------- FEATURES ----------------
X = df.drop("loan_status", axis=1)
y = df["loan_status"]

print("📊 Total Features:", len(X.columns))  # MUST be 15

# ---------------- SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------- SCALING ----------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------- MODEL ----------------
model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=7,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42,
    use_label_encoder=False,
    eval_metric="logloss"
)

# ---------------- TRAIN ----------------
print("\n🚀 Training Model...")
model.fit(X_train, y_train)

# ---------------- PREDICT ----------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# ---------------- EVALUATION ----------------
accuracy = accuracy_score(y_test, y_pred)

print("\n🔥 Accuracy:", round(accuracy * 100, 2), "%")
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))
print("🎯 ROC-AUC Score:", roc_auc_score(y_test, y_prob))
print("📉 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ---------------- SAVE MODEL ----------------
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/loan_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\n✅ Model & Scaler Saved Successfully!")