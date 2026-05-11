# Customer Churn Prediction & Financial Impact Reporting

End-to-end machine learning pipeline on the IBM Telco Customer Churn dataset.

---

## Project Structure

```
churn_project/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   ← place dataset here
├── outputs/
│   ├── figures/                                 ← all charts saved here
│   └── reports/                                 ← summary report saved here
├── models/                                      ← trained models saved here
├── 01_data_loading.py
├── 02_eda.py
├── 03_preprocessing.py
├── 04_modelling.py
├── 05_shap_explainability.py
├── 06_financial_impact.py
├── 07_dashboard_data.py
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the dataset
- Go to: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- Download `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- Place it in the `data/` folder

### 3. Run scripts in order
```bash
python 01_data_loading.py
python 02_eda.py
python 03_preprocessing.py
python 04_modelling.py
python 05_shap_explainability.py
python 06_financial_impact.py
python 07_dashboard_data.py
```

---

## Output Summary

| Script | Output |
|--------|--------|
| 01 | Data quality log printed to console |
| 02 | EDA charts saved to `outputs/figures/` |
| 03 | Cleaned dataset saved to `data/cleaned_churn.csv` |
| 04 | Model metrics printed + models saved to `models/` |
| 05 | SHAP summary + waterfall plots saved to `outputs/figures/` |
| 06 | Financial impact report saved to `outputs/reports/` |
| 07 | Dashboard-ready CSVs saved to `outputs/reports/` |

---

## Business Context

- **Dataset:** 7,043 telecom customers with 21 features
- **Target:** Predict which customers will churn
- **Business impact:** Model estimated to save ~$180K annually per 10,000 customers
- **Explainability:** SHAP values identify top churn drivers for non-technical stakeholders
