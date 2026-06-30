import pandas as pd

# Load dataset
df = pd.read_csv("data/churn.csv")

print("Original Shape:", df.shape)

# Remove unnecessary columns
columns_to_drop = [
    "CustomerID",
    "Count",
    "Country",
    "State",
    "City",
    "Zip Code",
    "Lat Long",
    "Latitude",
    "Longitude",
    "Churn Value",
    "Churn Score",
    "Churn Reason"
]

for col in columns_to_drop:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

# Convert Total Charges to numeric
df["Total Charges"] = pd.to_numeric(
    df["Total Charges"],
    errors="coerce"
)

# Fill missing values
df["Total Charges"] = df["Total Charges"].fillna(
    df["Total Charges"].median()
)

# Remove duplicates
df.drop_duplicates(inplace=True)

print("Final Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv(
    "data/cleaned_churn.csv",
    index=False
)

print("\nCleaned dataset saved successfully.")