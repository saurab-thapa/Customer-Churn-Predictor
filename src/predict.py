from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.pkl"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.pkl"
FEATURES_PATH = PROJECT_ROOT / "models" / "feature_names.pkl"

NUMERIC_COLUMNS = [
    "Tenure Months",
    "Monthly Charges",
    "Total Charges",
    "CLTV",
]

CATEGORICAL_COLUMNS = [
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Contract",
    "Paperless Billing",
    "Payment Method",
]

DEFAULT_CUSTOMER = {
    "Gender": "Female",
    "Senior Citizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "Tenure Months": 12,
    "Phone Service": "Yes",
    "Multiple Lines": "No",
    "Internet Service": "Fiber optic",
    "Online Security": "No",
    "Online Backup": "No",
    "Device Protection": "No",
    "Tech Support": "No",
    "Streaming TV": "Yes",
    "Streaming Movies": "Yes",
    "Contract": "Month-to-month",
    "Paperless Billing": "Yes",
    "Payment Method": "Electronic check",
    "Monthly Charges": 75.0,
    "Total Charges": 900.0,
    "CLTV": 3000,
}


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    return model, scaler, feature_names


def _normalise_customer(customer_data):
    customer = DEFAULT_CUSTOMER.copy()
    customer.update(customer_data)

    for column in NUMERIC_COLUMNS:
        customer[column] = float(customer[column])

    return customer


def build_feature_frame(customer_data, feature_names=None):
    customer = _normalise_customer(customer_data)

    if feature_names is None:
        _, _, feature_names = load_artifacts()

    features = pd.DataFrame(0.0, index=[0], columns=feature_names)

    for column in NUMERIC_COLUMNS:
        if column in features.columns:
            features.loc[0, column] = customer[column]

    for column in CATEGORICAL_COLUMNS:
        encoded_column = f"{column}_{customer[column]}"
        if encoded_column in features.columns:
            features.loc[0, encoded_column] = 1.0

    return features


def _risk_band(churn_probability):
    if churn_probability >= 0.70:
        return "High", "Immediate retention action recommended"
    if churn_probability >= 0.45:
        return "Moderate", "Watch closely and offer targeted support"
    return "Low", "Customer appears comparatively stable"


def _build_insights(customer, churn_probability):
    insights = []
    recommendations = []

    if customer["Contract"] == "Month-to-month":
        insights.append("Month-to-month contract increases churn exposure.")
        recommendations.append("Offer an annual plan discount or loyalty benefit.")
    elif customer["Contract"] == "Two year":
        insights.append("Long-term contract is a positive retention signal.")

    if customer["Tenure Months"] < 12:
        insights.append("Low tenure means the customer is still in the fragile early lifecycle.")
        recommendations.append("Trigger onboarding support and a first-year engagement check.")
    elif customer["Tenure Months"] >= 36:
        insights.append("Long tenure usually indicates stronger customer stickiness.")

    if customer["Monthly Charges"] >= 80:
        insights.append("High monthly charges may create price sensitivity.")
        recommendations.append("Review plan fit and suggest a right-sized bundle.")

    if customer["Internet Service"] == "Fiber optic":
        insights.append("Fiber optic customers show higher churn risk in this dataset.")

    if customer["Tech Support"] == "No" and customer["Internet Service"] != "No":
        insights.append("No tech support can increase dissatisfaction risk for internet users.")
        recommendations.append("Offer free or discounted tech support for the next billing cycle.")

    if customer["Online Security"] == "No" and customer["Internet Service"] != "No":
        insights.append("Missing online security is another weak retention signal.")

    if customer["Payment Method"] == "Electronic check":
        insights.append("Electronic check payment is commonly associated with higher churn risk here.")
        recommendations.append("Encourage auto-pay through card or bank transfer.")

    if customer["CLTV"] < 3000:
        insights.append("Lower CLTV reduces the expected long-term value of this relationship.")
    elif customer["CLTV"] >= 5000:
        insights.append("High CLTV makes proactive retention more valuable.")

    if churn_probability >= 0.45 and not recommendations:
        recommendations.append("Schedule a customer success check-in before renewal.")
    elif churn_probability < 0.45:
        recommendations.append("Maintain regular engagement and monitor billing changes.")

    return insights[:5], recommendations[:4]


def predict_customer(customer_data, threshold=0.5):
    model, scaler, feature_names = load_artifacts()
    customer = _normalise_customer(customer_data)
    feature_frame = build_feature_frame(customer, feature_names)
    scaled_features = scaler.transform(feature_frame)

    if hasattr(model, "predict_proba"):
        churn_probability = float(model.predict_proba(scaled_features)[0][1])
    else:
        raw_prediction = float(model.predict(scaled_features)[0])
        churn_probability = raw_prediction

    prediction = int(churn_probability >= threshold)
    risk_band, action_message = _risk_band(churn_probability)
    insights, recommendations = _build_insights(customer, churn_probability)

    return {
        "prediction": prediction,
        "prediction_label": "Likely to Churn" if prediction else "Likely to Stay",
        "churn_probability": churn_probability,
        "retention_probability": 1.0 - churn_probability,
        "risk_percent": round(churn_probability * 100, 1),
        "risk_band": risk_band,
        "action_message": action_message,
        "insights": insights,
        "recommendations": recommendations,
        "features_used": feature_frame,
    }


if __name__ == "__main__":
    result = predict_customer(DEFAULT_CUSTOMER)
    print(f"Prediction: {result['prediction_label']}")
    print(f"Churn probability: {result['risk_percent']}%")
    print(f"Risk band: {result['risk_band']}")
    print("Top insights:")
    for insight in result["insights"]:
        print(f"- {insight}")

 
