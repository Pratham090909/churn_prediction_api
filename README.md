# 📉 Customer Churn Prediction System

An end-to-end Machine Learning application that predicts whether a customer is likely to churn using customer demographics, account information, and service usage data.

**Live API:** https://churn-api-upw2.onrender.com | **Docs:** https://churn-api-upw2.onrender.com/docs

> The free Render tier sleeps when idle, so the first request after a pause can take up to a minute.

The project includes:

- Data Analysis & Feature Engineering
- Machine Learning Model Training
- FastAPI Backend Deployment (hosted on Render)
- Real-time Churn Prediction

---

# 🚀 Project Overview

Customer churn is one of the most important business problems in subscription-based industries. Acquiring a new customer is often more expensive than retaining an existing one.

This project helps identify customers who are likely to leave the company, allowing businesses to take proactive retention measures.

> **Note:** the model predicts the *likelihood* of churn. It does not confirm that a customer has already left.

---

# 🛠️ Tech Stack

### Machine Learning
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost

### Deployment
- FastAPI
- Uvicorn
- Render

### Visualization
- Matplotlib
- Seaborn

### Model Persistence
- Joblib

---

# 📊 Dataset

Dataset: [Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers)

Target Variable:

```text
Churn
```

Classes:

```text
0 → Customer Stays
1 → Customer Churns
```

---

# 🔍 Exploratory Data Analysis (EDA)

Performed analysis on:

- Customer tenure distribution
- Monthly charges distribution
- Total charges distribution
- Churn class distribution
- Contract type analysis
- Internet service analysis
- Payment method analysis

Key Findings:

- Month-to-month customers churn significantly more.
- Customers with Fiber Optic internet show higher churn rates.
- Longer tenure customers are less likely to churn.
- Electronic check users have relatively higher churn.

---

# ⚙️ Feature Engineering

Created additional business-oriented features:

### Number of Services

```python
num_services
```

Counts the total subscribed services.

### Monthly Contract Indicator

```python
is_monthly_contract
```

Identifies customers with month-to-month contracts.

### Average Monthly Charges

```python
avg_monthly_charges
```

Calculated using:

```python
TotalCharges / tenure
```

### Tenure Group

Categorized customers based on subscription duration.

---

# 🤖 Model Training

Models Evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

Final Selected Model:

```text
XGBoost Classifier
```

Reason:

- Best predictive performance
- Strong handling of non-linear relationships
- Excellent probability estimation

---

# 📈 Model Evaluation

Evaluation Metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score

Test-set Metrics:

| Metric | Score |
|----------|---------|
| ROC-AUC Score | 0.88 |
| Accuracy | 0.84 |
| Precision | 0.79 |
| Recall | 0.71 |
| F1 Score | 0.75 |

---

# 🏗️ Project Architecture

```text
 Client Request (JSON)
          │
          ▼
      FastAPI
          │
          ▼
 Feature Engineering
          │
          ▼
 Preprocessor Pipeline
          │
          ▼
   XGBoost Model
          │
          ▼
 Prediction Result
```

---

# 📂 Project Structure

```text
churn_prediction_api/
│
├── app.py                 # FastAPI Backend
├── flask_app.py           # Flask version of the API
│
├── churn_model.pkl        # Trained Model
├── preprocessor.pkl       # Saved Preprocessor
│
├── render.yaml            # Render deployment config
├── requirements.txt
├── LICENSE
└── README.md
```

---

# 🚀 Running the Project

## Step 1: Clone Repository

```bash
git clone https://github.com/Pratham090909/churn_prediction_api.git
cd churn_prediction_api
```

## Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 3: Start FastAPI Server

```bash
uvicorn app:app --reload
```

FastAPI Documentation:

```text
http://127.0.0.1:8000/docs
```

---

# 🧪 Example Request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 5,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.35,
    "TotalCharges": 351.75
  }'
```

---

# 📸 Application Screenshots

### Prediction Output

<img width="1835" height="406" alt="Screenshot 2026-06-03 014913" src="https://github.com/user-attachments/assets/fedfb9f4-d6c6-43f5-b423-2756ef1ca530" />


### FastAPI Swagger UI

<img width="1498" height="556" alt="Screenshot 2026-06-03 014647" src="https://github.com/user-attachments/assets/aff7cdb0-6985-4b05-a414-740e65b38a5e" />


---

# 🎯 Sample Prediction Output

```json
{
    "churn_probability": 0.8445,
    "churn": 1
}
```

Interpretation:

```text
Customer has an 84.45% probability of churning.
```

---

# 🔮 Future Improvements

- Docker Containerization
- `/predict_batch` endpoint (CSV in, ranked high-risk customers out)
- PostgreSQL Integration
- Model Monitoring
- Automated Retraining Pipeline with MLflow experiment tracking
- SHAP explanations for individual predictions

---

# 👨‍💻 Author

Pratham Bisht

Aspiring Machine Learning Engineer focused on building production-ready ML systems using Python, FastAPI, SQL, and Cloud Technologies.

[GitHub](https://github.com/Pratham090909) · [LinkedIn](https://linkedin.com/in/pratham-bisht-b5162b279)
