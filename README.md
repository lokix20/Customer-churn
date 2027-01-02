# IBM Telco Customer Churn Prediction and CLV Project

[![Tests](https://github.com/lokix20/Customer-churn/actions/workflows/tests.yml/badge.svg)](https://github.com/lokix20/Customer-churn/actions/workflows/tests.yml)

Python project for predicting customer churn, estimating remaining customer lifetime value (CLV), and suggesting retention actions on the IBM Telco Customer Churn dataset (7,043 rows, 21 columns).

Built by Loknath and Thanush as a data science domain project.

## Live Demo

Open the live demo: https://telco-churn-clv.onrender.com

Health check: https://telco-churn-clv.onrender.com/api/health

The demo runs on a free Render instance, so the first load after a gap can take some time.

## Screenshots

### Global SHAP Explainability

Global SHAP summary plot from `notebooks/06_explainability.ipynb` showing top churn drivers across customers.

![SHAP summary plot](docs/images/shap.png)

### Global SHAP Feature Importance

Bar chart ranking the top churn features by mean absolute SHAP value.

![SHAP global importance](docs/images/shap_global_importance.png)

### Single-Customer SHAP Explanations

SHAP waterfall plots comparing a high-risk customer and a low-risk customer.

![SHAP high-risk customer](docs/images/shap_customer_high_risk.png)

![SHAP low-risk customer](docs/images/shap_customer_low_risk.png)

## Repository Structure

```text
mlpa/
├── data/
│   └── Telco-Customer-Churn.csv   # Raw IBM Telco dataset (7,043 rows x 21 cols)
├── models/
│   └── xgb_churn.pkl              # Saved XGBoost classifier
├── notebooks/                     # Analysis and modeling notebooks
│   ├── 01_data_loading.ipynb      # Loading and missing-value checks
│   ├── 02_eda.ipynb               # Exploratory plots and summary notes
│   ├── 03_preprocessing.ipynb     # Train-test split, imputation, and scaling
│   ├── 04_churn_models.ipynb      # Baseline models (LogReg, RF, XGBoost)
│   ├── 05_tuning.ipynb            # 5-fold stratified CV and threshold checks
│   ├── 06_explainability.ipynb    # SHAP global and single-customer plots
│   ├── 07_clv_simple.ipynb        # 3-year discounted static CLV
│   ├── 08_clv_survival.ipynb      # Kaplan-Meier and Cox PH survival models
│   └── 09_segmentation.ipynb      # 2x2 risk-value customer segmentation
├── src/                           # Python modules used by CLI and web app
│   ├── config.py                  # Paths, constants, and feature column list
│   ├── data_loader.py             # Dataset loader and optional downloader
│   ├── preprocessing.py           # Train-only imputation and scaling pipeline
│   ├── model_trainer.py           # Training and test-set evaluation script
│   ├── inference.py               # Feature builder and single-customer scoring
│   ├── clv.py                     # Probability-based and static CLV helpers
│   ├── recommendations.py         # Rule-based retention actions and personas
│   ├── explainability.py          # Feature importance and rule-based notes
│   └── server.py                  # Standard-library HTTP server and JSON API
├── static/                        # Frontend CSS and JS files
├── templates/
│   └── index.html                 # Web dashboard template
├── tests/                         # Unit tests (unittest)
├── app.py                         # Web server entry point
├── main.py                        # CLI entry point
├── pyproject.toml                 # Project metadata
└── requirements.txt               # Python dependencies
```

## What Runs Where

- The notebooks in `notebooks/` run the full analysis, including SHAP plots (`06_explainability.ipynb`) and Lifelines survival models (`08_clv_survival.ipynb`).
- The web app in `app.py` and `src/` loads the saved XGBoost model (`models/xgb_churn.pkl`) to score a customer in real time, pairs it with a probability-based CLV estimate (`src/clv.py`), rule-based factor notes (`src/explainability.py`), and rule-based retention actions (`src/recommendations.py`).

## Leakage Prevention and Cost Settings

1. The dataset is split 80/20 with stratification (`random_state=42`) before any imputation or scaling. `SimpleImputer` (median for `TotalCharges`) and `StandardScaler` are fitted on `X_train` only.
2. Cost assumptions in `src/config.py` use `$500` for a false negative (missed churner) and `$50` for a false positive (unnecessary retention offer).

## Quickstart

### 1. Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Web App

```powershell
python app.py
```

Or pick a port through the CLI:

```powershell
python main.py --serve --port 5000
```

Open `http://localhost:5000` in a browser.

### 3. Train and Evaluate Models

```powershell
python main.py --train
```

Note: this overwrites `models/xgb_churn.pkl` with a freshly fitted model from `src/model_trainer.py`.

### 4. Run a Sample Prediction

```powershell
python main.py --predict
```

### 5. Run Unit Tests

```powershell
python -m unittest discover tests
```

## Prediction API (`POST /predict`)

Send a JSON customer object to `POST /predict` (also available at `POST /api/predict` for the web UI). Required fields are `tenure` (0 to 240), `MonthlyCharges` (greater than 0 and at most 1000), and `Contract` (`Month-to-month`, `One year`, or `Two year`). Invalid input returns HTTP `400` with an `error` message and a `details` map of field errors.

Sample request:

```json
{
  "tenure": 2,
  "MonthlyCharges": 95.5,
  "TotalCharges": 191.0,
  "Contract": "Month-to-month",
  "InternetService": "Fiber optic",
  "TechSupport": "No",
  "OnlineSecurity": "No",
  "PaymentMethod": "Electronic check"
}
```

Sample response (`200 OK`):

```json
{
  "churn_probability": 0.8448,
  "risk_tier": "HIGH",
  "clv": {
    "expected_remaining_months": 3.3,
    "clv_value": 112.35,
    "undiscounted_revenue": 315.15,
    "annualized_value": 1146.0
  },
  "recommendations": [
    {
      "action": "Contract Upgrade Incentive",
      "detail": "Offer a 15% discount or streaming bundle upgrade to transition from Month-to-Month to a 1-Year or 2-Year Contract.",
      "impact": "Reduces churn hazard rate by up to 94%"
    }
  ],
  "explanation": [
    {
      "factor": "Month-to-month Contract",
      "direction": "RISK",
      "weight": "+35%"
    }
  ]
}
```

## Test Set Metrics (N=1,409, threshold=0.50)

These numbers come from evaluating the models on the 20% stratified test split (`random_state=42`) with `src/preprocessing.py`:

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8412 | 0.6306 | 0.5052 | 0.7807 | 0.6134 |
| Random Forest | 0.8423 | 0.6559 | 0.5237 | 0.7968 | 0.6320 |
| XGBoost (`src/model_trainer.py`) | 0.8452 | 0.6601 | 0.5230 | 0.7888 | 0.6290 |
| XGBoost (saved `models/xgb_churn.pkl`) | 0.8475 | 0.6669 | 0.5126 | 0.8155 | 0.6295 |

## Limits and Future Work

- This project uses the public IBM Telco Customer Churn dataset (7,043 rows). It does not use real company customer data.
- Retention campaign costs and offer conversion rates are not tracked in the dataset. Cost settings (`$500` false negative and `$50` false positive) and retention action impact notes are fixed assumptions.
- The web app uses probability-based CLV (`src/clv.py`) and rule-based factor notes (`src/explainability.py`). Full SHAP plots and Lifelines survival curves run in `notebooks/06_explainability.ipynb` and `notebooks/08_clv_survival.ipynb`.
- With more time, we would serve notebook SHAP values and survival curves directly from the prediction API, validate on real company billing and support records, and measure retention offer results with A/B tests.

## Team and Contributions

- **Loknath Mundru**: preprocessing, modelling, threshold, web app, and integration.
- **Thanush Masika**: EDA, SHAP, CLV, survival analysis, and segmentation.
