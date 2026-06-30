# Customer Churn Predictor

A machine learning project that predicts whether a telecom customer is likely to churn and presents the result through an interactive Streamlit dashboard.

The project covers the full workflow: data preprocessing, exploratory analysis, model training, evaluation, saved model artifacts, and a dashboard for customer-level churn prediction.

## Project Overview

Customer churn prediction helps a business identify customers who may leave so that retention teams can take action early. This project uses historical customer data to estimate churn probability and provides practical retention recommendations based on the customer's profile.

The model is intended for risk prioritization. It gives probability-based predictions, not guaranteed outcomes.

## Features

- Cleans and prepares raw customer churn data
- Handles missing values and duplicate records
- Encodes categorical variables using one-hot encoding
- Trains a balanced Random Forest classifier
- Saves trained model, scaler, and feature names
- Evaluates model performance with accuracy, precision, recall, F1-score, and confusion matrix
- Generates EDA and model evidence plots
- Provides an interactive Streamlit dashboard
- Shows churn probability, retention probability, risk band, insights, and recommended actions

## Model Performance

Current evaluation results:

| Metric | Value |
| --- | ---: |
| Accuracy | 77.08% |
| Churn Precision | 57% |
| Churn Recall | 79% |
| Churn F1-score | 66% |

Confusion matrix:

```text
[[769 240]
 [ 83 317]]
```

The model has strong recall for churn customers, meaning it identifies many customers who are actually likely to churn. Precision is moderate, so some customers may be flagged as risky even if they do not churn.

## Dashboard

The Streamlit dashboard includes three main sections:

- `Predict Churn`: enter a customer profile and get churn probability, risk level, and recommendations
- `Business Insights`: view key customer churn patterns from the dataset
- `Model Evidence`: view model performance information, feature importance, and confusion matrix

Run the dashboard with:

```bash
streamlit run app/streamlit_app.py
```

Then open:

```text
http://localhost:8501
```

## Project Structure

```text
Customer_Churn_Predictor/
|-- app/
|   `-- streamlit_app.py
|-- data/
|   |-- churn.csv
|   `-- cleaned_churn.csv
|-- models/
|   |-- churn_model.pkl
|   |-- feature_names.pkl
|   `-- scaler.pkl
|-- reports/
|   `-- plots/
|       |-- churn_distribution.png
|       |-- confusion_matrix.png
|       |-- contract_vs_churn.png
|       |-- feature_importance.png
|       |-- gender_vs_churn.png
|       `-- monthly_charges.png
|-- src/
|   |-- confusion_matrix_plot.py
|   |-- data_preprocessing.py
|   |-- eda.py
|   |-- evaluate_model.py
|   |-- feature_importance.py
|   |-- predict.py
|   `-- train_model.py
|-- requirements.txt
`-- README.md
```

## Setup Instructions

Create and activate a virtual environment:

```bash
python -m venv venv
```

On Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How To Run The Project

### 1. Preprocess the data

```bash
python src/data_preprocessing.py
```

This reads `data/churn.csv`, cleans it, and saves `data/cleaned_churn.csv`.

### 2. Train the model

```bash
python src/train_model.py
```

This trains the Random Forest model and saves the model artifacts in `models/`.

### 3. Evaluate the model

```bash
python src/evaluate_model.py
```

This prints accuracy, classification report, and confusion matrix.

### 4. Generate model plots

```bash
python src/confusion_matrix_plot.py
python src/feature_importance.py
```

These scripts save visual outputs inside `reports/plots/`.

### 5. Run prediction from Python

```bash
python src/predict.py
```

This runs a sample customer prediction using the saved model.

### 6. Launch the dashboard

```bash
streamlit run app/streamlit_app.py
```

## Main Technologies Used

- Python
- Pandas
- Scikit-learn
- Random Forest Classifier
- Joblib
- Matplotlib
- Seaborn
- Streamlit

## Dataset

The dataset contains telecom customer information such as:

- Demographics
- Account tenure
- Phone and internet services
- Contract type
- Billing and payment method
- Monthly and total charges
- Customer lifetime value
- Churn label

The target column is:

```text
Churn Label
```

## Important Notes

- The model predicts churn risk based on historical patterns in the dataset.
- Predictions should be used as decision support, not as final business decisions.
- The current model is suitable for academic, internship, and demonstration purposes.
- For production use, the project would need model monitoring, retraining workflows, stronger validation, and deployment hardening.

## Future Improvements

- Add automated tests for preprocessing and prediction
- Store evaluation metrics in a file instead of hardcoding dashboard values
- Compare Random Forest with models such as XGBoost and Logistic Regression
- Add cross-validation and hyperparameter tuning
- Add dashboard screenshots to the README
- Improve deployment setup with Docker or cloud hosting

## Status

The project is operational and ready for demonstration. It can preprocess data, train the model, evaluate performance, run predictions, and serve the Streamlit dashboard.
