from pathlib import Path
import sys

import pandas as pd
import streamlit as st
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import DEFAULT_CUSTOMER, predict_customer


DATA_PATH = PROJECT_ROOT / "data" / "cleaned_churn.csv"
PLOTS_DIR = PROJECT_ROOT / "reports" / "plots"


st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="chart_with_upwards_trend",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1180px;
        }
        .app-header {
            padding: 1.1rem 1.25rem;
            border: 1px solid rgba(148, 163, 184, 0.45);
            border-radius: 8px;
            background: linear-gradient(135deg, #0f172a 0%, #164e63 100%);
            margin-bottom: 1rem;
        }
        .app-header h1 {
            margin: 0 0 0.35rem 0;
            font-size: 2.1rem;
            letter-spacing: 0;
            color: #f8fafc;
        }
        .app-header p {
            margin: 0;
            color: #dbeafe;
            font-size: 1rem;
            line-height: 1.5;
        }
        .result-panel {
            border: 1px solid rgba(148, 163, 184, 0.45);
            border-radius: 8px;
            padding: 1rem;
            background: #111827;
            color: #f8fafc;
            margin: 0.75rem 0 1rem 0;
        }
        .result-panel h3 {
            color: #ffffff;
            margin: 0 0 0.45rem 0;
        }
        .result-panel p {
            color: #e5e7eb;
            margin: 0;
        }
        .risk-high {
            border-left: 6px solid #c0392b;
        }
        .risk-moderate {
            border-left: 6px solid #d68910;
        }
        .risk-low {
            border-left: 6px solid #2e7d32;
        }
        div[data-testid="stMetric"] {
            background: #111827;
            border: 1px solid rgba(148, 163, 184, 0.45);
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] p,
        div[data-testid="stMetric"] div {
            color: #f8fafc;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def show_plot(filename, caption):
    plot_path = PLOTS_DIR / filename
    if plot_path.exists():
        st.image(Image.open(plot_path), caption=caption, width="stretch")
    else:
        st.info(f"{caption} plot is not available yet.")


def yes_no(label, value="No"):
    return st.selectbox(label, ["No", "Yes"], index=["No", "Yes"].index(value))


try:
    df = load_data()
except FileNotFoundError:
    df = pd.DataFrame()


st.markdown(
    """
    <div class="app-header">
        <h1>Customer Churn Predictor</h1>
        <p>
            Estimate churn probability for an individual customer and translate
            the model output into practical retention actions.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


if not df.empty:
    churn_rate = (df["Churn Label"].eq("Yes").mean() * 100).round(1)
    avg_monthly = df["Monthly Charges"].mean().round(2)
    median_tenure = int(df["Tenure Months"].median())

    metric_cols = st.columns(4)
    metric_cols[0].metric("Customers", f"{len(df):,}")
    metric_cols[1].metric("Dataset churn rate", f"{churn_rate}%")
    metric_cols[2].metric("Avg monthly charge", f"${avg_monthly}")
    metric_cols[3].metric("Median tenure", f"{median_tenure} months")


predict_tab, insights_tab, evidence_tab = st.tabs(
    ["Predict Churn", "Business Insights", "Model Evidence"]
)


with predict_tab:
    st.subheader("Customer Profile")

    with st.form("customer_form"):
        profile_col, service_col, billing_col = st.columns(3)

        with profile_col:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = yes_no("Senior citizen", DEFAULT_CUSTOMER["Senior Citizen"])
            partner = yes_no("Partner", DEFAULT_CUSTOMER["Partner"])
            dependents = yes_no("Dependents", DEFAULT_CUSTOMER["Dependents"])
            tenure = st.slider("Tenure months", 0, 72, int(DEFAULT_CUSTOMER["Tenure Months"]))

        with service_col:
            phone_service = yes_no("Phone service", DEFAULT_CUSTOMER["Phone Service"])
            multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"], index=1)
            online_security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"], index=1)
            streaming_movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"], index=1)

        with billing_col:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = yes_no("Paperless billing", DEFAULT_CUSTOMER["Paperless Billing"])
            payment = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly = st.number_input("Monthly charges", min_value=0.0, max_value=200.0, value=75.0, step=1.0)
            total = st.number_input("Total charges", min_value=0.0, max_value=10000.0, value=900.0, step=50.0)
            cltv = st.number_input("Customer lifetime value", min_value=0, max_value=10000, value=3000, step=100)

        submitted = st.form_submit_button("Predict customer risk", width="stretch")

    customer = {
        "Gender": gender,
        "Senior Citizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "Tenure Months": tenure,
        "Phone Service": phone_service,
        "Multiple Lines": multiple_lines,
        "Internet Service": internet,
        "Online Security": online_security,
        "Online Backup": online_backup,
        "Device Protection": device_protection,
        "Tech Support": tech_support,
        "Streaming TV": streaming_tv,
        "Streaming Movies": streaming_movies,
        "Contract": contract,
        "Paperless Billing": paperless,
        "Payment Method": payment,
        "Monthly Charges": monthly,
        "Total Charges": total,
        "CLTV": cltv,
    }

    if submitted:
        try:
            result = predict_customer(customer)
            risk_class = f"risk-{result['risk_band'].lower()}"

            st.markdown(
                f"""
                <div class="result-panel {risk_class}">
                    <h3>{result['prediction_label']}</h3>
                    <p><strong>{result['risk_band']} risk:</strong> {result['action_message']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            result_cols = st.columns(3)
            result_cols[0].metric("Churn probability", f"{result['risk_percent']}%")
            result_cols[1].metric("Retention probability", f"{result['retention_probability'] * 100:.1f}%")
            result_cols[2].metric("Decision threshold", "50%")

            st.progress(min(int(result["risk_percent"]), 100))

            insight_col, action_col = st.columns(2)
            with insight_col:
                st.subheader("Why this customer may churn")
                for item in result["insights"]:
                    st.write(f"- {item}")

            with action_col:
                st.subheader("Recommended next actions")
                for item in result["recommendations"]:
                    st.write(f"- {item}")

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
    else:
        st.info("Complete the profile and run a prediction to view churn probability and retention actions.")


with insights_tab:
    st.subheader("What your analysis shows")
    st.write(
        "Your project already covers the full ML workflow: preprocessing, EDA, model training, "
        "evaluation, visual reporting, and a deployable Streamlit interface."
    )

    insight_cols = st.columns(2)
    with insight_cols[0]:
        st.markdown(
            """
            - Lower tenure customers need early lifecycle attention.
            - Month-to-month contracts are the clearest churn risk segment.
            - Higher monthly charges can increase price sensitivity.
            - Fiber optic customers deserve service-quality monitoring.
            """
        )

    with insight_cols[1]:
        st.markdown(
            """
            - Long-term contracts improve retention stability.
            - Higher CLTV customers justify proactive save offers.
            - Support and security add-ons can become retention levers.
            - Payment method patterns can help prioritize outreach.
            """
        )

    chart_cols = st.columns(2)
    with chart_cols[0]:
        show_plot("churn_distribution.png", "Churn distribution")
        show_plot("contract_vs_churn.png", "Contract versus churn")
    with chart_cols[1]:
        show_plot("monthly_charges.png", "Monthly charges")
        show_plot("gender_vs_churn.png", "Gender versus churn")


with evidence_tab:
    st.subheader("Model Performance")
    perf_cols = st.columns(3)
    perf_cols[0].metric("Accuracy", "77.08%")
    perf_cols[1].metric("Recall", "79%")
    perf_cols[2].metric("Precision", "57%")

    st.write(
        "The model uses a balanced Random Forest trained on one-hot encoded customer, "
        "service, contract, and billing features."
    )

    evidence_cols = st.columns(2)
    with evidence_cols[0]:
        show_plot("feature_importance.png", "Feature importance")
    with evidence_cols[1]:
        show_plot("confusion_matrix.png", "Confusion matrix")


st.caption("Customer Churn Prediction using Machine Learning | Random Forest Classifier")
