from __future__ import annotations

import io
import urllib.error

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)
TARGET = "Churn"
DROP_COLUMNS = ["customerID", TARGET]
NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def clean_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean the IBM-style telecom churn data."""
    data = frame.copy()
    data.columns = [str(column).strip() for column in data.columns]
    required = set(FEATURES + [TARGET])
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    data = data.drop_duplicates()
    for column in NUMERIC_FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data[TARGET] = data[TARGET].astype(str).str.strip().str.title()
    data = data[data[TARGET].isin(["Yes", "No"])]
    if data.empty:
        raise ValueError("No rows with Churn values of Yes or No were found.")
    return data


@st.cache_data(show_spinner=False)
def load_default_data() -> pd.DataFrame:
    return pd.read_csv(DATA_URL)


@st.cache_resource(show_spinner="Training the churn model...")
def train_model(data: pd.DataFrame):
    X = data[FEATURES].copy()
    y = (data[TARGET] == "Yes").astype(int)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("classifier", LogisticRegression(
                max_iter=1500, class_weight="balanced", random_state=42
            )),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1 Score": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "confusion_matrix": confusion_matrix(y_test, predictions),
        "test_size": len(y_test),
    }
    return pipeline, metrics


def risk_label(probability: float) -> tuple[str, str]:
    if probability >= 0.65:
        return "High Risk", "🔴"
    if probability >= 0.35:
        return "Medium Risk", "🟠"
    return "Low Risk", "🟢"


def retention_tip(row: dict) -> str:
    tips = []
    if row.get("Contract") == "Month-to-month":
        tips.append("Offer a suitable longer-term contract with clear pricing.")
    if row.get("TechSupport") == "No":
        tips.append("Offer a technical-support plan or proactive support check-in.")
    if row.get("OnlineSecurity") == "No":
        tips.append("Explain available online-security options.")
    if row.get("PaymentMethod") == "Electronic check":
        tips.append("Offer convenient automatic payment options.")
    if row.get("tenure", 0) <= 12:
        tips.append("Prioritise onboarding and an early customer-success check-in.")
    if not tips:
        tips.append("Review recent customer feedback and service interactions before selecting an intervention.")
    return " ".join(tips)


def main():
    st.title("📉 Customer Churn Prediction System")
    st.caption("Machine learning insights to help teams understand customer retention risk.")

    with st.sidebar:
        st.header("Data source")
        uploaded_data = st.file_uploader("Upload a compatible customer CSV", type=["csv"])
        st.caption("Expected format: IBM Telco Customer Churn columns.")
        st.divider()
        st.markdown("**Model**")
        st.write("Logistic Regression")
        st.write("Stratified 80/20 holdout split")
        st.write("Preprocessing fitted on training data only")

    try:
        if uploaded_data is not None:
            raw = pd.read_csv(uploaded_data)
            source_name = uploaded_data.name
        else:
            raw = load_default_data()
            source_name = "IBM Telco Customer Churn (public sample)"
        data = clean_dataset(raw)
    except Exception as exc:
        st.error(f"Could not load the dataset: {exc}")
        st.info("Upload a CSV containing the IBM Telco churn columns using the sidebar.")
        st.stop()

    try:
        model, metrics = train_model(data)
    except Exception as exc:
        st.error(f"Model training failed: {exc}")
        st.stop()

    churn_count = int((data[TARGET] == "Yes").sum())
    retained_count = int((data[TARGET] == "No").sum())
    churn_rate = churn_count / len(data)

    overview_tab, predict_tab, batch_tab, insights_tab = st.tabs(
        ["📊 Overview", "🔮 Single Prediction", "📁 Batch Prediction", "🧠 Model Insights"]
    )

    with overview_tab:
        st.subheader("Customer portfolio overview")
        st.caption(f"Data source: {source_name}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total customers", f"{len(data):,}")
        c2.metric("Churned customers", f"{churn_count:,}")
        c3.metric("Retained customers", f"{retained_count:,}")
        c4.metric("Observed churn rate", f"{churn_rate:.1%}")

        left, right = st.columns(2)
        with left:
            churn_plot = pd.DataFrame({
                "Status": ["Retained", "Churned"],
                "Customers": [retained_count, churn_count],
            })
            fig = px.pie(
                churn_plot, names="Status", values="Customers", hole=0.55,
                title="Customer churn distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
        with right:
            contract_plot = (
                data.assign(churn_flag=(data[TARGET] == "Yes").astype(int))
                .groupby("Contract", as_index=False)["churn_flag"]
                .mean()
                .rename(columns={"churn_flag": "Churn rate"})
            )
            fig = px.bar(
                contract_plot, x="Contract", y="Churn rate",
                title="Observed churn rate by contract", text_auto=".1%"
            )
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Sample customer records")
        st.dataframe(data.head(10), use_container_width=True, hide_index=True)

    with predict_tab:
        st.subheader("Predict churn for one customer")
        st.write("Enter the customer's current profile and service details.")
        with st.form("customer_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
                partner = st.selectbox("Has partner", ["Yes", "No"])
                dependents = st.selectbox("Has dependents", ["Yes", "No"])
                tenure = st.slider("Tenure (months)", 0, 72, 12)
            with col2:
                phone = st.selectbox("Phone service", ["Yes", "No"])
                multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
                internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
                security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
                backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
            with col3:
                protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
                support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
                tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
                movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

            col4, col5, col6 = st.columns(3)
            with col4:
                paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            with col5:
                payment = st.selectbox(
                    "Payment method",
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                )
            with col6:
                monthly = st.number_input("Monthly charges", min_value=0.0, max_value=500.0, value=70.0, step=1.0)
                total = st.number_input("Total charges", min_value=0.0, max_value=100000.0, value=float(tenure * monthly), step=10.0)

            submitted = st.form_submit_button("Predict churn risk", type="primary", use_container_width=True)

        if submitted:
            customer = {
                "gender": gender, "SeniorCitizen": senior, "Partner": partner,
                "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
                "MultipleLines": multiple, "InternetService": internet,
                "OnlineSecurity": security, "OnlineBackup": backup,
                "DeviceProtection": protection, "TechSupport": support,
                "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
                "PaperlessBilling": paperless, "PaymentMethod": payment,
                "MonthlyCharges": monthly, "TotalCharges": total,
            }
            customer_frame = pd.DataFrame([customer], columns=FEATURES)
            probability = float(model.predict_proba(customer_frame)[0, 1])
            predicted = "Likely to churn" if probability >= 0.5 else "Likely to stay"
            label, emoji = risk_label(probability)

            st.divider()
            result1, result2, result3 = st.columns(3)
            result1.metric("Prediction", predicted)
            result2.metric("Churn probability", f"{probability:.1%}")
            result3.metric("Risk category", f"{emoji} {label}")
            st.progress(probability)
            st.info("Suggested next step: " + retention_tip(customer))
            st.caption("Risk bands are illustrative: below 35% low, 35–64% medium, 65%+ high. They are not calibrated intervention thresholds.")

    with batch_tab:
        st.subheader("Batch customer predictions")
        st.write("Upload a CSV with the same customer feature columns. The Churn and customerID columns, if present, are ignored.")
        batch_file = st.file_uploader("Choose customer CSV", type=["csv"], key="batch_csv")
        if batch_file is not None:
            try:
                batch = pd.read_csv(batch_file)
                missing = sorted(set(FEATURES) - set(batch.columns))
                if missing:
                    st.error("Missing columns: " + ", ".join(missing))
                else:
                    batch_features = batch[FEATURES].copy()
                    for column in NUMERIC_FEATURES:
                        batch_features[column] = pd.to_numeric(batch_features[column], errors="coerce")
                    probabilities = model.predict_proba(batch_features)[:, 1]
                    output = batch.copy()
                    output["Churn_Probability"] = probabilities.round(4)
                    output["Predicted_Churn"] = np.where(probabilities >= 0.5, "Yes", "No")
                    output["Risk_Level"] = [risk_label(p)[0] for p in probabilities]
                    st.metric("Customers scored", f"{len(output):,}")
                    st.dataframe(output.head(100), use_container_width=True, hide_index=True)
                    st.download_button(
                        "⬇️ Download predictions CSV",
                        data=output.to_csv(index=False).encode("utf-8"),
                        file_name="customer_churn_predictions.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
            except Exception as exc:
                st.error(f"Could not process this file: {exc}")

    with insights_tab:
        st.subheader("Holdout model evaluation")
        st.caption("Metrics are calculated on a stratified test split. Your results may vary if the dataset changes.")
        metric_cols = st.columns(5)
        for column, key in zip(metric_cols, ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]):
            column.metric(key, f"{metrics[key]:.1%}")
        cm = metrics["confusion_matrix"]
        cm_frame = pd.DataFrame(
            cm, index=["Actual stay", "Actual churn"],
            columns=["Predicted stay", "Predicted churn"]
        )
        st.write("Confusion matrix")
        st.dataframe(cm_frame, use_container_width=True)
        st.caption(f"Holdout rows: {metrics['test_size']:,} | Classification threshold: 0.50")

        st.subheader("Model coefficients")
        try:
            preprocessor = model.named_steps["preprocess"]
            classifier = model.named_steps["classifier"]
            names = preprocessor.get_feature_names_out()
            coefficients = classifier.coef_[0]
            coef_frame = pd.DataFrame({"Feature": names, "Coefficient": coefficients})
            coef_frame["Direction"] = np.where(coef_frame["Coefficient"] > 0, "Higher churn association", "Lower churn association")
            coef_frame["Magnitude"] = coef_frame["Coefficient"].abs()
            top = coef_frame.nlargest(15, "Magnitude").sort_values("Coefficient")
            fig = px.bar(
                top, x="Coefficient", y="Feature", color="Direction",
                orientation="h", title="15 strongest logistic-regression coefficients"
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Coefficients show model associations, not causal effects.")
        except Exception as exc:
            st.warning(f"Could not display coefficient chart: {exc}")

    st.divider()
    st.caption("Built with Python, Pandas, Scikit-learn, Plotly and Streamlit. For educational and decision-support use only.")


if __name__ == "__main__":
    main()
