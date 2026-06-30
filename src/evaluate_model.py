import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load Dataset
df = pd.read_csv("data/cleaned_churn.csv")

# Encode Target
df["Churn Label"] = df["Churn Label"].map({
    "Yes": 1,
    "No": 0
})

# Features
X = df.drop("Churn Label", axis=1)
y = df["Churn Label"]

# Same transformation used during training
X = pd.get_dummies(X, drop_first=True)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Load scaler and model
scaler = joblib.load("models/scaler.pkl")
model = joblib.load("models/churn_model.pkl")

X_test = scaler.transform(X_test)

# Prediction
y_pred = model.predict(X_test)

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))