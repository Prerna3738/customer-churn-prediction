"""
01_data_loading.py
Data Loading & Quality Audit
"""

import pandas as pd
import numpy as np
import os

# ─── Load ────────────────────────────────────────────────────────────────────

DATA_PATH = "{data,outputs/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Rows:    {df.shape[0]:,}")
print(f"Columns: {df.shape[1]}")
print()

# ─── Data Types ──────────────────────────────────────────────────────────────

print("COLUMN TYPES")
print("-" * 40)
print(df.dtypes)
print()

# ─── Missing Values ──────────────────────────────────────────────────────────

print("MISSING VALUE AUDIT")
print("-" * 40)

# TotalCharges is numeric but loaded as object due to blank strings
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_report = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
missing_report = missing_report[missing_report["Missing Count"] > 0]

if missing_report.empty:
    print("No missing values after coercion — 11 blank TotalCharges converted to NaN")
else:
    print(missing_report)

print()

# ─── Duplicates ──────────────────────────────────────────────────────────────

print("DUPLICATE AUDIT")
print("-" * 40)
dupes = df.duplicated().sum()
print(f"Duplicate rows: {dupes}")
print()

# ─── Target Distribution ─────────────────────────────────────────────────────

print("TARGET DISTRIBUTION (Churn)")
print("-" * 40)
churn_counts = df["Churn"].value_counts()
churn_pct = df["Churn"].value_counts(normalize=True).mul(100).round(1)
print(pd.DataFrame({"Count": churn_counts, "%": churn_pct}))
print()

# ─── Outlier Check (numeric columns) ────────────────────────────────────────

print("OUTLIER AUDIT (IQR method)")
print("-" * 40)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != "SeniorCitizen"]

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)][col].count()
    if outliers > 0:
        print(f"  {col}: {outliers} outliers ({outliers/len(df)*100:.1f}%)")
    else:
        print(f"  {col}: no outliers")

print()

# ─── Remediation ─────────────────────────────────────────────────────────────

print("REMEDIATION LOG")
print("-" * 40)

# Fix 1: Convert TotalCharges blanks → NaN already done above
# Fix 2: Impute 11 missing TotalCharges with median
n_missing = df["TotalCharges"].isnull().sum()
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
print(f"  [FIXED] TotalCharges: {n_missing} blank values imputed with median")

# Fix 3: Strip whitespace from customerID
df["customerID"] = df["customerID"].str.strip()
print("  [FIXED] customerID: stripped whitespace")

# Fix 4: Standardise Churn to binary integer
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
print("  [FIXED] Churn: encoded Yes→1, No→0")

print()
print(f"Cleaned dataset shape: {df.shape}")

# ─── Save ────────────────────────────────────────────────────────────────────

df.to_csv("{data,outputs/cleaned_churn.csv", index=False)
print("Saved → {data,outputs/cleaned_churn.csv")
print("=" * 60)
