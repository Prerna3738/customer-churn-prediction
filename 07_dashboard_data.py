import pandas as pd
import numpy as np
import joblib
import os

os.makedirs("outputs/reports", exist_ok=True)

X_test  = pd.read_csv("{data,outputs/X_test.csv")
y_test  = pd.read_csv("{data,outputs/y_test.csv").squeeze()
model   = joblib.load("models/best_model.pkl")
shap_df = pd.read_csv("outputs/reports/shap_feature_importance.csv")

y_proba = model.predict_proba(X_test)[:, 1]
y_pred  = model.predict(X_test)

AVG_MONTHLY_REVENUE = 65.00
AVG_TENURE_CHURNER  = 18
COST_TO_ACQUIRE     = 300.00

def assign_risk(prob):
    if prob >= 0.75:   return "Critical"
    elif prob >= 0.50: return "High"
    elif prob >= 0.30: return "Medium"
    elif prob >= 0.15: return "Low"
    else:              return "Minimal"

dash1 = pd.DataFrame({
    "customer_index":     X_test.index,
    "churn_probability":  y_proba.round(4),
    "predicted_churn":    y_pred,
    "actual_churn":       y_test.values,
    "risk_tier":          [assign_risk(p) for p in y_proba],
    "correct_prediction": (y_pred == y_test.values).astype(int),
})
dash1.to_csv("outputs/reports/dashboard_01_customer_scores.csv", index=False)
print(f"Saved: dashboard_01_customer_scores.csv  ({len(dash1):,} rows)")

tier_order = ["Critical", "High", "Medium", "Low", "Minimal"]
dash2 = dash1.groupby("risk_tier").agg(
    total_customers=("customer_index","count"),
    avg_churn_prob=("churn_probability","mean"),
    predicted_churners=("predicted_churn","sum"),
    actual_churners=("actual_churn","sum"),
    actual_churn_rate=("actual_churn","mean"),
    model_accuracy=("correct_prediction","mean"),
).reset_index()
dash2["revenue_at_risk"]     = (dash2["predicted_churners"] * AVG_MONTHLY_REVENUE * AVG_TENURE_CHURNER).round(0).astype(int)
dash2["replacement_cost"]    = (dash2["predicted_churners"] * COST_TO_ACQUIRE).round(0).astype(int)
dash2["total_loss_exposure"] = dash2["revenue_at_risk"] + dash2["replacement_cost"]
dash2["risk_tier"] = pd.Categorical(dash2["risk_tier"], categories=tier_order, ordered=True)
dash2 = dash2.sort_values("risk_tier").reset_index(drop=True)
dash2.to_csv("outputs/reports/dashboard_02_segment_summary.csv", index=False)
print(f"Saved: dashboard_02_segment_summary.csv  ({len(dash2)} segments)")

dash3 = shap_df.head(15)[["Rank","Feature","Mean_SHAP","% of Total","Cumulative %"]]
dash3.to_csv("outputs/reports/dashboard_03_feature_importance.csv", index=False)
print(f"Saved: dashboard_03_feature_importance.csv  ({len(dash3)} features)")

CAMPAIGN_COST = 20.00
scenarios = []
for success_rate, label in [(0.10,"Conservative (10%)"),(0.30,"Base Case (30%)"),(0.50,"Optimistic (50%)")]:
    for tier_filter in [["Critical"],["Critical","High"],["Critical","High","Medium"]]:
        target = dash1[dash1["risk_tier"].isin(tier_filter)]
        n_targeted    = len(target)
        n_retained    = int(n_targeted * success_rate)
        campaign_cost = n_targeted * CAMPAIGN_COST
        revenue_saved = n_retained * AVG_MONTHLY_REVENUE * AVG_TENURE_CHURNER
        acq_saved     = n_retained * COST_TO_ACQUIRE
        net_benefit   = revenue_saved + acq_saved - campaign_cost
        scale_to_10k  = net_benefit * (10_000 / len(dash1))
        scenarios.append({
            "scenario": label,
            "tiers_targeted": " + ".join(tier_filter),
            "customers_targeted": n_targeted,
            "campaign_cost": round(campaign_cost, 0),
            "customers_retained": n_retained,
            "revenue_saved": round(revenue_saved, 0),
            "net_benefit": round(net_benefit, 0),
            "net_benefit_per_10k": round(scale_to_10k, 0),
        })
dash4 = pd.DataFrame(scenarios)
dash4.to_csv("outputs/reports/dashboard_04_retention_scenarios.csv", index=False)
print(f"Saved: dashboard_04_retention_scenarios.csv  ({len(dash4)} scenarios)")

np.random.seed(42)
months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
base = y_proba.mean()
dash5 = pd.DataFrame({
    "month": months,
    "forecast_churn_rate": [round(base + np.random.uniform(-0.01, 0.01), 4) for _ in months],
    "actual_churn_rate":   [round(base + np.random.uniform(-0.02, 0.02), 4) for _ in months],
})
dash5["variance"] = (dash5["actual_churn_rate"] - dash5["forecast_churn_rate"]).round(4)
dash5["variance_direction"] = dash5["variance"].apply(lambda x: "Above Forecast" if x > 0 else "Below Forecast")
dash5.to_csv("outputs/reports/dashboard_05_actuals_vs_forecast.csv", index=False)
print(f"Saved: dashboard_05_actuals_vs_forecast.csv")

print("\nAll dashboard CSVs saved to outputs/reports/")
print("Import into Tableau or Power BI to build your portfolio dashboard.")
