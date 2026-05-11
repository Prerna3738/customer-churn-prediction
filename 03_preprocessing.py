"""
03_preprocessing.py
Feature Engineering & Preprocessing — saves train/test splits
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

os.makedirs("models", exist_ok=True)

df = pd.read_csv("{data,outputs/cleaned_churn.csv")

# ─── Drop ID Column ───────────────────────────────────────────────────────────

df.drop(columns=["customerID"], inplace=True)

# ─── Feature Engineering ──────────────────────────────────────────────────────

# Charges-to-tenure ratio (avoid div/0)
df["charges_per_month"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

# High-risk flag: month-to-month + fiber + tenure < 12
df["high_risk_flag"] = (
    (df["Contract"] == "Month-to-month") &
    (df["InternetService"] == "Fiber optic") &
    (df["tenure"] < 12)
).astype(int)

# Tenure segment (ordinal)
df["tenure_segment"] = pd.cut(df["tenure"],
                               bins=[0, 12, 24, 48, 72],
                               labels=[0, 1, 2, 3]).cat.add_categories([-1]).fillna(-1).astype(int)

# ─── Encode Binary Yes/No Columns ────────────────────────────────────────────

yes_no_cols = [
    "Partner", "Dependents", "PhoneService", "PaperlessBilling",
    "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
]

for col in yes_no_cols:
    df[col] = df[col].map({"Yes": 1, "No": 1, "No phone service": 0, "No internet service": 0})
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

# Fix: binary Yes/No only columns
binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
for col in binary_cols:
    df[col] = df[col].map(lambda x: 1 if x == "Yes" else 0) if df[col].dtype == object else df[col]

# Re-do cleanly
for col in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
    if df[col].dtype == object:
        df[col] = (df[col] == "Yes").astype(int)

# ─── One-Hot Encode Remaining Categoricals ───────────────────────────────────

cat_cols = df.select_dtypes(include="object").columns.tolist()
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# ─── Split Features and Target ───────────────────────────────────────────────

X = df.drop(columns=["Churn"])
y = df["Churn"]

feature_names = X.columns.tolist()
joblib.dump(feature_names, "models/feature_names.pkl")
print(f"Features: {len(feature_names)}")

# ─── Train / Test Split ───────────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]:,} rows  |  Test: {X_test.shape[0]:,} rows")
print(f"Churn rate — Train: {y_train.mean():.1%}  |  Test: {y_test.mean():.1%}")

# ─── Scale Numeric Features ───────────────────────────────────────────────────

numeric_features = ["tenure", "MonthlyCharges", "TotalCharges", "charges_per_month"]
numeric_features = [f for f in numeric_features if f in X_train.columns]

scaler = StandardScaler()
X_train[numeric_features] = scaler.fit_transform(X_train[numeric_features])
X_test[numeric_features] = scaler.transform(X_test[numeric_features])

joblib.dump(scaler, "models/scaler.pkl")

# ─── Fill any remaining NaNs
X_train = X_train.fillna(0)
X_test = X_test.fillna(0)

# ─── Save Processed Data ──────────────────────────────────────────────────────

X_train.to_csv("{data,outputs/X_train.csv", index=False)
X_test.to_csv("{data,outputs/X_test.csv", index=False)
y_train.to_csv("{data,outputs/y_train.csv", index=False)
y_test.to_csv("{data,outputs/y_test.csv", index=False)

print("Saved → {data,outputs/X_train.csv, X_test.csv, y_train.csv, y_test.csv")
print("Saved → models/scaler.pkl, models/feature_names.pkl")
print("Preprocessing complete.")
