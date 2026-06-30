import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv("data/cleaned_churn.csv")

# Encode target
df["Churn Label"] = df["Churn Label"].map({
    "Yes": 1,
    "No": 0
})

# Features
X = df.drop("Churn Label", axis=1)

# Same encoding used in training
X = pd.get_dummies(X, drop_first=True)

# Load model
model = joblib.load("models/churn_model.pkl")

# Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

top_features = importance.sort_values(
    ascending=False
).head(15)

print(top_features)

# Plot
plt.figure(figsize=(10,6))
top_features.sort_values().plot(kind="barh")

plt.title("Top 15 Features Affecting Customer Churn")

plt.tight_layout()

plt.savefig(
    "reports/plots/feature_importance.png"
)

plt.show()