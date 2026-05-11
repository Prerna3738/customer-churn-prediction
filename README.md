# Customer Churn Prediction & Financial Impact Reporting

End-to-end machine learning pipeline predicting customer churn with quantified business impact.

## Results

| Model | AUC-ROC | Precision | Recall | F1 |
|-------|---------|-----------|--------|----|
| Logistic Regression | 0.84 | 0.51 | 0.80 | 0.62 |
| Random Forest | 0.84 | 0.54 | 0.72 | 0.61 |
| **XGBoost (best)** | **0.84** | **0.52** | **0.77** | **0.62** |

**Financial Impact (base case, 30% retention success):**
- ~$1.65M net benefit scaled to 10,000 customers annually
- Critical + High risk segments: $595K combined loss exposure

**Top Churn Drivers (SHAP):**
1. Contract_Two year (21.9% of feature importance)
2. Tenure (14.9%)
3. Contract_One year (9.5%)
4. Charges per month (9.1%)
5. Fiber optic internet (8.4%)

## Project Structure

| Script | Description |
|--------|-------------|
| `01_data_loading.py` | Data quality audit — 11 missing values remediated |
| `02_eda.py` | 8 exploratory charts saved to `outputs/figures/` |
| `03_preprocessing.py` | Feature engineering + train/test split |
| `04_modelling.py` | Train Logistic Regression, Random Forest, XGBoost |
| `05_shap_explainability.py` | SHAP feature importance + waterfall plots |
| `06_financial_impact.py` | Retention scenarios + loss exposure by segment |
| `07_dashboard_data.py` | 5 dashboard-ready CSVs for Tableau / Power BI |

## Setup

```bash
pip3 install -r requirements.txt
```

Download dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place in `{data,outputs/` folder, then run scripts 01–07 in order.

## Dataset
IBM Telco Customer Churn — 7,043 customers, 21 features
