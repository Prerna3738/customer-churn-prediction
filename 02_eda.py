"""
02_eda.py
Exploratory Data Analysis — saves all charts to outputs/figures/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import os

os.makedirs("outputs/figures", exist_ok=True)

df = pd.read_csv("{data,outputs/cleaned_churn.csv")

PALETTE = {"0": "#2196F3", "1": "#F44336"}
sns.set_theme(style="whitegrid", font_scale=1.1)

# ─── 1. Churn Distribution ───────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(6, 4))
counts = df["Churn"].value_counts()
bars = ax.bar(["No Churn", "Churn"], counts.values, color=["#2196F3", "#F44336"], width=0.5)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
            f"{val:,}\n({val/len(df)*100:.1f}%)", ha="center", fontsize=11)
ax.set_title("Churn Distribution", fontweight="bold")
ax.set_ylabel("Customer Count")
ax.set_ylim(0, counts.max() * 1.2)
plt.tight_layout()
plt.savefig("outputs/figures/01_churn_distribution.png", dpi=150)
plt.close()
print("Saved: 01_churn_distribution.png")

# ─── 2. Churn Rate by Contract Type ─────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 4))
contract_churn = df.groupby("Contract")["Churn"].mean().mul(100).sort_values(ascending=False)
bars = ax.barh(contract_churn.index, contract_churn.values,
               color=["#F44336", "#FF9800", "#4CAF50"])
for bar, val in zip(bars, contract_churn.values):
    ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", fontsize=11)
ax.set_title("Churn Rate by Contract Type", fontweight="bold")
ax.set_xlabel("Churn Rate (%)")
ax.set_xlim(0, contract_churn.max() * 1.25)
plt.tight_layout()
plt.savefig("outputs/figures/02_churn_by_contract.png", dpi=150)
plt.close()
print("Saved: 02_churn_by_contract.png")

# ─── 3. Churn Rate by Internet Service ──────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 4))
internet_churn = df.groupby("InternetService")["Churn"].mean().mul(100).sort_values(ascending=False)
colors = ["#F44336", "#FF9800", "#4CAF50"]
bars = ax.barh(internet_churn.index, internet_churn.values, color=colors)
for bar, val in zip(bars, internet_churn.values):
    ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", fontsize=11)
ax.set_title("Churn Rate by Internet Service", fontweight="bold")
ax.set_xlabel("Churn Rate (%)")
ax.set_xlim(0, internet_churn.max() * 1.25)
plt.tight_layout()
plt.savefig("outputs/figures/03_churn_by_internet.png", dpi=150)
plt.close()
print("Saved: 03_churn_by_internet.png")

# ─── 4. Tenure Distribution by Churn ────────────────────────────────────────

fig, ax = plt.subplots(figsize=(8, 4))
for label, color, name in [(1, "#F44336", "Churned"), (0, "#2196F3", "Retained")]:
    subset = df[df["Churn"] == label]["tenure"]
    ax.hist(subset, bins=30, alpha=0.6, color=color, label=name, edgecolor="white")
ax.set_title("Tenure Distribution by Churn Status", fontweight="bold")
ax.set_xlabel("Tenure (months)")
ax.set_ylabel("Customer Count")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/figures/04_tenure_distribution.png", dpi=150)
plt.close()
print("Saved: 04_tenure_distribution.png")

# ─── 5. Monthly Charges by Churn ────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 4))
df.boxplot(column="MonthlyCharges", by="Churn", ax=ax,
           boxprops=dict(color="#333"), medianprops=dict(color="#F44336", linewidth=2))
ax.set_title("Monthly Charges by Churn Status", fontweight="bold")
ax.set_xlabel("Churn (0 = No, 1 = Yes)")
ax.set_ylabel("Monthly Charges ($)")
plt.suptitle("")
plt.tight_layout()
plt.savefig("outputs/figures/05_monthly_charges_boxplot.png", dpi=150)
plt.close()
print("Saved: 05_monthly_charges_boxplot.png")

# ─── 6. Churn Rate by Payment Method ────────────────────────────────────────

fig, ax = plt.subplots(figsize=(8, 4))
payment_churn = df.groupby("PaymentMethod")["Churn"].mean().mul(100).sort_values(ascending=False)
bars = ax.barh(payment_churn.index, payment_churn.values,
               color=["#F44336", "#FF9800", "#4CAF50", "#2196F3"])
for bar, val in zip(bars, payment_churn.values):
    ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", fontsize=10)
ax.set_title("Churn Rate by Payment Method", fontweight="bold")
ax.set_xlabel("Churn Rate (%)")
ax.set_xlim(0, payment_churn.max() * 1.3)
plt.tight_layout()
plt.savefig("outputs/figures/06_churn_by_payment.png", dpi=150)
plt.close()
print("Saved: 06_churn_by_payment.png")

# ─── 7. Correlation Heatmap (numeric features) ───────────────────────────────

fig, ax = plt.subplots(figsize=(7, 5))
numeric_df = df[["tenure", "MonthlyCharges", "TotalCharges", "Churn", "SeniorCitizen"]]
corr = numeric_df.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn", center=0,
            linewidths=0.5, ax=ax)
ax.set_title("Correlation Matrix", fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/figures/07_correlation_heatmap.png", dpi=150)
plt.close()
print("Saved: 07_correlation_heatmap.png")

# ─── 8. Churn Rate: Tenure < 12 months ──────────────────────────────────────

df["tenure_segment"] = pd.cut(df["tenure"],
                               bins=[0, 12, 24, 48, 72],
                               labels=["0–12 mo", "13–24 mo", "25–48 mo", "49–72 mo"])
fig, ax = plt.subplots(figsize=(7, 4))
tenure_churn = df.groupby("tenure_segment", observed=True)["Churn"].mean().mul(100)
bars = ax.bar(tenure_churn.index, tenure_churn.values,
              color=["#F44336", "#FF9800", "#4CAF50", "#2196F3"], width=0.5)
for bar, val in zip(bars, tenure_churn.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f"{val:.1f}%", ha="center", fontsize=11)
ax.set_title("Churn Rate by Tenure Segment", fontweight="bold")
ax.set_ylabel("Churn Rate (%)")
ax.set_ylim(0, tenure_churn.max() * 1.2)
plt.tight_layout()
plt.savefig("outputs/figures/08_churn_by_tenure_segment.png", dpi=150)
plt.close()
print("Saved: 08_churn_by_tenure_segment.png")

print("\nEDA complete — all charts saved to outputs/figures/")
