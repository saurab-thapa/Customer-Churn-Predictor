import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("data/cleaned_churn.csv")

# Target Variable
df["Churn Label"] = df["Churn Label"].map({
    "Yes": 1,
    "No": 0
})

# Features and Target
X = df.drop("Churn Label", axis=1)
y = df["Churn Label"]

# Convert categorical columns
X = pd.get_dummies(X, drop_first=True)

# Save feature names
joblib.dump(
    X.columns.tolist(),
    "models/feature_names.pkl"
)

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# Quick Accuracy Check
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")

# Save Model
joblib.dump(
    model,
    "models/churn_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print("Model saved successfully!")