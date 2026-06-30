import pandas as pd
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# Load Data
df = pd.read_csv("data/cleaned_churn.csv")

df["Churn Label"] = df["Churn Label"].map({
    "Yes": 1,
    "No": 0
})

X = df.drop("Churn Label", axis=1)
y = df["Churn Label"]

X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = joblib.load("models/scaler.pkl")
model = joblib.load("models/churn_model.pkl")

X_test = scaler.transform(X_test)

y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig(
    "reports/plots/confusion_matrix.png"
)

plt.show()