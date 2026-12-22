from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(page_title="ChurnLens", page_icon="📉", layout="wide")
st.title("ChurnLens")
st.caption("Customer churn risk prediction and actionable segmentation")

if not (ARTIFACTS / "churn_model.joblib").exists():
    st.warning("No trained model found. Run `python src/download_data.py` and `python src/train.py` first.")
    st.stop()

try:
    model = joblib.load(ARTIFACTS / "churn_model.joblib")
except (AttributeError, ImportError, ModuleNotFoundError, ValueError):
    # The serialized artifact may have been created with a different
    # scikit-learn version. Rebuild the same proposed model from the bundled
    # public CSV so the hosted demo remains reproducible across environments.
    from src.train import add_features, build_models, load_data, make_preprocessor

    live_df = add_features(load_data())
    live_y = live_df.pop("ChurnFlag")
    live_model = build_models(make_preprocessor(live_df))["Voting Ensemble"]
    live_model.fit(live_df, live_y)
    model = live_model
metrics = pd.read_json(ARTIFACTS / "metrics.json", typ="series")

left, right = st.columns([1, 1])
with left:
    st.subheader("Score a customer")
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.number_input("Monthly charges", min_value=0.0, value=70.0, step=5.0)
    total = st.number_input("Total charges", min_value=0.0, value=float(tenure * monthly), step=50.0)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    payment = st.selectbox("Payment method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)",
    ])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    support = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
    if st.button("Predict churn risk", type="primary"):
        row = pd.DataFrame([{
            "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
            "tenure": tenure, "PhoneService": "Yes", "MultipleLines": "No",
            "InternetService": internet, "OnlineSecurity": "No", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": support, "StreamingTV": "No",
            "StreamingMovies": "No", "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
            "ServiceCount": 1, "MonthlyToTotalRatio": monthly / (total + 1),
        }])
        probability = float(model.predict_proba(row)[0, 1])
        st.metric("Churn probability", f"{probability:.1%}")
        if probability >= 0.5:
            st.error("High risk: prioritize retention outreach.")
        else:
            st.success("Lower risk: continue loyalty and service monitoring.")

with right:
    st.subheader("Model snapshot")
    st.metric("Best model", str(metrics["best_model"]))
    st.metric("Test F1", f"{float(metrics['models'][metrics['best_model']]['test_f1']):.3f}")
    st.metric("Test ROC-AUC", f"{float(metrics['models'][metrics['best_model']]['test_roc_auc']):.3f}")
    st.info("The model is a decision-support prototype, not an automatic decision-maker. Thresholds should be reviewed with business and customer-care teams.")

    summary_path = ARTIFACTS / "cluster_summary.csv"
    if summary_path.exists():
        st.subheader("Customer segment summary")
        summary = pd.read_csv(summary_path).set_index("Cluster")
        summary["churn_rate"] = summary["churn_rate"].map(lambda x: f"{x:.1%}")
        st.dataframe(summary, use_container_width=True)
