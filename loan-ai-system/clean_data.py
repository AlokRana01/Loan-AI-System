import pandas as pd

# ---------------- LOAD ----------------
df = pd.read_csv("data/loan_approval_dataset.csv")

print("Original Shape:", df.shape)

# ---------------- FIX COLUMN NAMES ----------------
df.columns = df.columns.str.strip().str.lower()

print("Columns after cleaning:", df.columns)

# ---------------- CHECK TARGET ----------------
if "loan_status" not in df.columns:
    raise Exception("❌ 'loan_status' column not found after cleaning!")

print("Original Target Values:", df["loan_status"].unique())

# ---------------- CLEAN TARGET ----------------
df["loan_status"] = df["loan_status"].astype(str).str.strip().str.lower()

df["loan_status"] = df["loan_status"].map({
    "approved": 1,
    "rejected": 0
})

# Remove invalid rows
df = df[df["loan_status"].notna()]

df["loan_status"] = df["loan_status"].astype(int)

print("Clean Target Values:", df["loan_status"].unique())

# ---------------- SAVE ----------------
df.to_csv("data/cleaned_loan_data.csv", index=False)

print("✅ Clean dataset saved successfully!")