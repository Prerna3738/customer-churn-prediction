import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from datetime import date

os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)

AVG_MONTHLY_REVENUE     = 65.00
AVG_TENURE_CHURNER      = 18
COST_TO_ACQUIRE         = 300.00
RETENTION_CAMPAIGN_COST = 20.00
RETENTION_SUCCESS_RATE  = 0.30

X_test  = pd.read_csv("{data,outputs/X_test.csv")
y_test  = pd.read_csv("{data,outputs/y_test.csv").squeeze()
model   = joblib.load("models/best_model.pkl")

y_proba = model.predict_proba(X_test)[:, 1]
y_pred  = model.predict(X_test)

def assign_risk(prob):
    if prob >= 0.75:   return "Critical"
    elif prob >= 0.50: return "High"
    elif prob >= 0.30: return "Medium"
    elif prob >= 0.15: return "Low"
    else:              return "Minimal"

results_df = X_test.copy()
results_df["actual_churn"]      = y_test.values
results_df["predicted_churn"]   = y_pred
results_df["churn_probability"] = y_proba
results_df["risk_segment"]      = results_df["churn_probability"].apply(assign_risk)

tier_order = ["Critical", "High", "Medium", "Low", "Minimal"]
results_df["risk_segment"] = pd.Categorical(results_df["risk_segment"], categories=tier_order, ordered=True)

segment_summary = results_df.groupby("risk_segment", observed=True).agg(
    customer_count=("churn_probability", "count"),
    avg_churn_prob=("churn_probability", "mean"),
    actual_churn_rate=("actual_churn", "mean")
).reset_index()
segment_summary["estimated_churners"]  = (segment_summary["customer_count"] * segment_summary["avg_churn_prob"]).round(0).astype(int)
segment_summary["revenue_at_risk"]     = (segment_summary["estimated_churners"] * AVG_MONTHLY_REVENUE * AVG_TENURE_CHURNER).round(0)
segment_summary["replacement_cost"]    = (segment_summary["estimated_churners"] * COST_TO_ACQUIRE).round(0)
segment_summary["total_loss_exposure"] = segment_summary["revenue_at_risk"] + segment_summary["replacement_cost"]

print("RISK SEGMENT ANALYSIS")
print(segment_summary.to_string(index=False))

target_mask  = results_df["risk_segment"].isin(["Critical", "High"])
target_df    = results_df[target_mask]
n_targeted   = len(target_df)
campaign_cost = n_targeted * RETENTION_CAMPAIGN_COST
n_retained   = int(n_targeted * RETENTION_SUCCESS_RATE)
revenue_saved = n_retained * AVG_MONTHLY_REVENUE * AVG_TENURE_CHURNER
acquisition_saved = n_retained * COST_TO_ACQUIRE
total_saved  = revenue_saved + acquisition_saved
net_benefit  = total_saved - campaign_cost
net_benefit_10k = net_benefit * (10_000 / len(results_df))

print(f"\nCustomers targeted:    {n_targeted:,}")
print(f"Campaign cost:         ${campaign_cost:,.0f}")
print(f"Customers retained:    {n_retained:,}")
print(f"Revenue saved:         ${revenue_saved:,.0f}")
print(f"Net benefit:           ${net_benefit:,.0f}")
print(f"Scaled to 10k cust:    ~${net_benefit_10k:,.0f} annually")

scenarios = {
    "Baseline\n(No Action)": 0,
    "Low\n(10%)": int(n_targeted*0.10)*(AVG_MONTHLY_REVENUE*AVG_TENURE_CHURNER+COST_TO_ACQUIRE) - n_targeted*RETENTION_CAMPAIGN_COST,
    "Base Case\n(30%)": net_benefit,
    "Optimistic\n(50%)": int(n_targeted*0.50)*(AVG_MONTHLY_REVENUE*AVG_TENURE_CHURNER+COST_TO_ACQUIRE) - n_targeted*RETENTION_CAMPAIGN_COST,
}
fig, ax = plt.subplots(figsize=(9, 5))
colors = ["#9E9E9E", "#FF9800", "#4CAF50", "#2196F3"]
bars = ax.bar(scenarios.keys(), [v/1000 for v in scenarios.values()], color=colors, width=0.5)
for bar, val in zip(bars, scenarios.values()):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+(max(scenarios.values())/1000*0.02),
            f"${val/1000:,.0f}K", ha="center", fontsize=11, fontweight="bold")
ax.set_ylabel("Net Financial Benefit ($K)")
ax.set_title("Retention Scenario Analysis", fontweight="bold")
ax.axhline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.savefig("outputs/figures/16_retention_scenarios.png", dpi=150)
plt.close()
print("Saved: 16_retention_scenarios.png")

fig, ax = plt.subplots(figsize=(9, 5))
seg_colors = ["#F44336","#FF5722","#FF9800","#FFC107","#4CAF50"]
bars = ax.bar(segment_summary["risk_segment"], segment_summary["total_loss_exposure"]/1000, color=seg_colors, width=0.5)
for bar, val in zip(bars, segment_summary["total_loss_exposure"]):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f"${val/1000:,.0f}K", ha="center", fontsize=10, fontweight="bold")
ax.set_ylabel("Total Loss Exposure ($K)")
ax.set_title("Estimated Loss Exposure by Risk Segment", fontweight="bold")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("outputs/figures/17_loss_exposure_by_segment.png", dpi=150)
plt.close()
print("Saved: 17_loss_exposure_by_segment.png")

results_df[["predicted_churn","churn_probability","risk_segment","actual_churn"]].to_csv("outputs/reports/customer_risk_scores.csv", index=False)
segment_summary.to_csv("outputs/reports/segment_loss_exposure.csv", index=False)

report = f"""
{'='*70}
CUSTOMER CHURN FINANCIAL IMPACT REPORT
Generated: {date.today().strftime('%B %d, %Y')}
{'='*70}
Total customers scored:      {len(results_df):,}
Predicted churners:          {y_pred.sum():,} ({y_pred.mean():.1%})
Actual churn rate (test):    {y_test.mean():.1%}

Avg monthly revenue:         ${AVG_MONTHLY_REVENUE:.2f}
Avg churner tenure:          {AVG_TENURE_CHURNER} months
Acquisition cost:            ${COST_TO_ACQUIRE:.2f}
Campaign cost/customer:      ${RETENTION_CAMPAIGN_COST:.2f}
Retention success rate:      {RETENTION_SUCCESS_RATE:.0%}

BASE CASE (30% SUCCESS)
Customers targeted:          {n_targeted:,}
Campaign cost:               ${campaign_cost:,.0f}
Customers retained:          {n_retained:,}
Net benefit:                 ${net_benefit:,.0f}
Scaled to 10,000 customers:  ~${net_benefit_10k:,.0f} annually

RECOMMENDATIONS
1. Prioritize Critical + High risk segments for retention campaigns
2. Target month-to-month customers with fiber internet < 12 months tenure
3. Offer contract upgrade incentives to month-to-month customers
4. Review electronic check payment customers for friction reduction
{'='*70}
"""
print(report)
with open("outputs/reports/financial_impact_report.txt", "w") as f:
    f.write(report)
print("Saved: outputs/reports/financial_impact_report.txt")
print("Financial impact analysis complete.")
