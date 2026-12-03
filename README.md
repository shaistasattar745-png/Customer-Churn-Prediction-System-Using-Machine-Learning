# Customer Churn Prediction System Using Machine Learning

An end-to-end machine learning project that estimates telecom customer churn risk using the IBM Telco Customer Churn sample dataset. It includes data cleaning, exploratory analysis, a leakage-safe preprocessing and classification pipeline, model evaluation, single-customer prediction, batch CSV prediction, and an interactive Streamlit dashboard.

> **Educational use:** This model demonstrates patterns in a historical sample dataset. Predictions are estimates, not guarantees or proof of why a customer leaves. Validate on current, representative data before making business decisions.

## Features
- Dataset loading from IBM's public sample CSV or a user-uploaded CSV
- Exploratory dashboard with churn distribution and segment analysis
- Logistic Regression pipeline with numeric imputation, scaling, categorical imputation and one-hot encoding
- Stratified holdout evaluation: accuracy, precision, recall, F1 and ROC-AUC
- Single-customer churn probability and risk band
- Batch predictions with downloadable CSV
- Feature coefficient insights for an interpretable baseline model

## Dataset
**IBM Telco Customer Churn** — 7,043 records and 21 columns. The target is `Churn` (Yes/No). The identifier `customerID` is excluded from model features. Blank `TotalCharges` values are converted to missing values and imputed inside the fitted preprocessing pipeline.

Source: [IBM sample dataset](https://github.com/IBM/telco-customer-churn-on-icp4d)  
Direct CSV: [Telco-Customer-Churn.csv](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)

## Run locally
```bash
git clone https://github.com/shaistasattar745-png/Customer-Churn-Prediction-System-Using-Machine-Learning.git
cd Customer-Churn-Prediction-System-Using-Machine-Learning
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app downloads the IBM CSV on first launch. If the source is unavailable, upload a compatible CSV from the sidebar.

## Deploy on Streamlit Community Cloud
1. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Select this repository and the `main` branch.
3. Set the main file path to `app.py`.
4. Deploy. No secrets are required.

## Input schema for uploaded prediction CSV
Use the IBM dataset columns. `Churn` and `customerID` are optional for prediction; if present they are ignored. All remaining model input columns must be present.

## Project structure
```
.
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Limitations
- This is a retrospective, cross-sectional sample; it is not a time-aware churn forecast.
- Accuracy alone is insufficient for imbalanced classification; review recall, precision, F1 and ROC-AUC.
- Risk bands are illustrative thresholds, not calibrated business policies.
- The model does not estimate the effect or profitability of retention interventions.

## License
Project code: MIT. Dataset rights and terms remain with the dataset publisher; see the linked IBM source.
