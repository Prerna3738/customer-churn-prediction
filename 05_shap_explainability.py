import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import os

os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)

X_test  = pd.read_csv("{data,outputs/X_test.csv")
y_test  = pd.read_csv("{data,outputs/y_test.csv").squeeze()
model   = joblib.load("models/best_model.pkl")

explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

fig, ax = plt.subplots(figsize=(9, 7))
shap.summary_plot(shap_values, X_test, plot_type="bar", max_display=15, show=False)
plt.title("Top 15 Features by Mean |SHAP| Value", fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig("outputs/figures/13_shap_bar_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 13_shap_bar_summary.png")

fig, ax = plt.subplots(figsize=(9, 7))
shap.summary_plot(shap_values, X_test, max_display=15, show=False)
plt.title("SHAP Value Distribution", fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig("outputs/figures/14_shap_beeswarm.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 14_shap_beeswarm.png")

mean_shap = pd.DataFrame({
    "Feature":   X_test.columns,
    "Mean_SHAP": np.abs(shap_values).mean(axis=0)
}).sort_values("Mean_SHAP", ascending=False).reset_index(drop=True)
mean_shap["Rank"] = mean_shap.index + 1
mean_shap["% of Total"] = (mean_shap["Mean_SHAP"] / mean_shap["Mean_SHAP"].sum() * 100).round(1)
mean_shap["Cumulative %"] = mean_shap["% of Total"].cumsum().round(1)
print(mean_shap.head(15).to_string(index=False))
mean_shap.to_csv("outputs/reports/shap_feature_importance.csv", index=False)
print("Saved: outputs/reports/shap_feature_importance.csv")

y_proba = model.predict_proba(X_test)[:, 1]
churned_idx = y_test[y_test == 1].index
high_risk_local = pd.Series(y_proba, index=y_test.index)[churned_idx].idxmax()
local_pos = X_test.index.get_loc(high_risk_local)

shap_exp = shap.Explanation(
    values=shap_values[local_pos],
    base_values=explainer.expected_value,
    data=X_test.iloc[local_pos].values,
    feature_names=X_test.columns.tolist()
)
fig, ax = plt.subplots(figsize=(9, 6))
shap.waterfall_plot(shap_exp, max_display=12, show=False)
plt.title("SHAP Waterfall — High-Risk Customer", fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig("outputs/figures/15_shap_waterfall_example.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 15_shap_waterfall_example.png")
print("SHAP complete.")
