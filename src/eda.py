import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv("data/cleaned_churn.csv")

os.makedirs("reports/plots", exist_ok=True)

# Churn Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Churn Label", data=df)
plt.title("Churn Distribution")
plt.savefig("reports/plots/churn_distribution.png")
plt.close()

# Gender vs Churn
plt.figure(figsize=(6,4))
sns.countplot(x="Gender", hue="Churn Label", data=df)
plt.title("Gender vs Churn")
plt.savefig("reports/plots/gender_vs_churn.png")
plt.close()

# Contract vs Churn
plt.figure(figsize=(8,5))
sns.countplot(x="Contract", hue="Churn Label", data=df)
plt.title("Contract Type vs Churn")
plt.xticks(rotation=15)
plt.savefig("reports/plots/contract_vs_churn.png")
plt.close()

# Monthly Charges
plt.figure(figsize=(8,5))
sns.histplot(df["Monthly Charges"], kde=True)
plt.title("Monthly Charges Distribution")
plt.savefig("reports/plots/monthly_charges.png")
plt.close()

print("EDA completed.")