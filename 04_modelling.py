"""
04_modelling.py
Model Training & Evaluation — Logistic Regression, Random Forest, XGBoost
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score
)
from xgboost import XGBClassifier
import joblib
import os

os.makedirs("models", exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)

# ─── Load Data ───────────────────────────────────────────────────────────────

X_train = pd.read_csv("{data,outputs/X_train.csv")
X_test  = pd.read_csv("{data,outputs/X_test.csv")
y_train = pd.read_csv("{data,outputs/y_train.csv").squeeze()
y_test  = pd.read_csv("{data,outputs/y_test.csv").squeeze()

# ─── Define Models ───────────────────────────────────────────────────────────

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced",
        max_depth=10, random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        use_label_encoder=False, eval_metric="logloss",
        random_state=42, n_jobs=-1
    )
}

# ─── Train, Evaluate, Save ───────────────────────────────────────────────────

results = {}

print("=" * 60)
print("MODEL EVALUATION RESULTS")
print("=" * 60)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_proba)
    ap  = average_precision_score(y_test, y_proba)

    report = classification_report(y_test, y_pred, output_dict=True)
    precision_churn = report["1"]["precision"]
    recall_churn    = report["1"]["recall"]
    f1_churn        = report["1"]["f1-score"]

    results[name] = {
        "model":     model,
        "y_pred":    y_pred,
        "y_proba":   y_proba,
        "AUC-ROC":   auc,
        "Avg Prec":  ap,
        "Precision": precision_churn,
        "Recall":    recall_churn,
        "F1":        f1_churn,
    }

    print(f"\n{name}")
    print(f"  AUC-ROC:   {auc:.4f}")
    print(f"  Avg Prec:  {ap:.4f}")
    print(f"  Precision (churn): {precision_churn:.4f}")
    print(f"  Recall    (churn): {recall_churn:.4f}")
    print(f"  F1        (churn): {f1_churn:.4f}")

    joblib.dump(model, f"models/{name.lower().replace(' ', '_')}.pkl")

print()

# ─── Best Model = XGBoost ────────────────────────────────────────────────────

best_name  = "XGBoost"
best       = results[best_name]
best_model = best["model"]
joblib.dump(best_model, "models/best_model.pkl")
print(f"Best model saved → models/best_model.pkl  ({best_name})")

# ─── ROC Curve Comparison ────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 5))
colors = ["#2196F3", "#4CAF50", "#F44336"]

for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    ax.plot(fpr, tpr, color=color, lw=2,
            label=f"{name} (AUC = {res['AUC-ROC']:.3f})")

ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve Comparison", fontweight="bold")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig("outputs/figures/09_roc_curves.png", dpi=150)
plt.close()
print("Saved: 09_roc_curves.png")

# ─── Precision-Recall Curve ──────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 5))

for (name, res), color in zip(results.items(), colors):
    prec, rec, _ = precision_recall_curve(y_test, res["y_proba"])
    ax.plot(rec, prec, color=color, lw=2,
            label=f"{name} (AP = {res['Avg Prec']:.3f})")

ax.axhline(y=y_test.mean(), color="k", linestyle="--", lw=1, label="Baseline")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve Comparison", fontweight="bold")
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig("outputs/figures/10_precision_recall_curves.png", dpi=150)
plt.close()
print("Saved: 10_precision_recall_curves.png")

# ─── Confusion Matrix (XGBoost) ──────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(5, 4))
cm = confusion_matrix(y_test, best["y_pred"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Predicted: No", "Predicted: Yes"],
            yticklabels=["Actual: No", "Actual: Yes"])
ax.set_title(f"Confusion Matrix — {best_name}", fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/figures/11_confusion_matrix_xgb.png", dpi=150)
plt.close()
print("Saved: 11_confusion_matrix_xgb.png")

# ─── Model Comparison Bar Chart ──────────────────────────────────────────────

metrics = ["Precision", "Recall", "F1", "AUC-ROC"]
model_names = list(results.keys())
x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(9, 5))
for i, (name, res) in enumerate(results.items()):
    vals = [res[m] for m in metrics]
    bars = ax.bar(x + i * width, vals, width, label=name,
                  color=colors[i], alpha=0.85)

ax.set_xticks(x + width)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Score")
ax.set_title("Model Performance Comparison (Churn Class)", fontweight="bold")
ax.legend()
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
plt.tight_layout()
plt.savefig("outputs/figures/12_model_comparison.png", dpi=150)
plt.close()
print("Saved: 12_model_comparison.png")

print("\nModelling complete.")
