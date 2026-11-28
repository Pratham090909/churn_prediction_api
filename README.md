# 📉 Customer Churn Prediction System

An end-to-end Machine Learning application that predicts whether a customer is likely to churn using customer demographics, account information, and service usage data.

**Live API:** https://churn-api-upw2.onrender.com | Docs: https://churn-api-upw2.onrender.com/docs

> The free Render tier sleeps when idle, so the first request after a pause can take up to a minute.

The project includes:

- Data Analysis & Feature Engineering
- Machine Learning Model Training
- FastAPI Backend Deployment
- Docker Containerization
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
- Docker
- Render

### Visualization
- Matplotlib
- Seaborn

### Model Persistence
- Pickle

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

Decision Threshold:

```text
churn = 1 when churn_probability > 0.4
```

The threshold is set below the default 0.5 to catch more potential churners (higher recall), since missing a customer who leaves is usually costlier than a false alarm.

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

The whole service is packaged in a Docker container and deployed on Render.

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
├── Dockerfile             # Container image definition
├── .dockerignore          # Files excluded from the image
├── render.yaml            # Render deployment config (Docker)
├── requirements.txt
├── LICENSE
└── README.md
```

---

# 🚀 Running the Project

## Option 1: Docker (recommended)

```bash
git clone https://github.com/Pratham090909/churn_prediction_api.git
cd churn_prediction_api
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## Option 2: Local Python environment

```bash
git clone https://github.com/Pratham090909/churn_prediction_api.git
cd churn_prediction_api

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
uvicorn app:app --reload
```

Requires Python 3.11 or newer.

## Open the API

```text
http://127.0.0.1:8000/       → health check
http://127.0.0.1:8000/docs   → Swagger UI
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

In Swagger UI (`/docs`), open `POST /predict`, click **Try it out**, and paste the JSON above as the request body.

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

- `/predict_batch` endpoint (CSV in, ranked high-risk customers out)
- Pydantic input validation and proper HTTP error codes
- PostgreSQL Integration
- Model Monitoring
- Automated Retraining Pipeline with MLflow experiment tracking
- SHAP explanations for individual predictions

---

# 👨‍💻 Author

Pratham Bisht

Aspiring Machine Learning Engineer focused on building production-ready ML systems using Python, FastAPI, SQL, and Cloud Technologies.

[GitHub](https://github.com/Pratham090909) · [LinkedIn](https://linkedin.com/in/pratham-bisht-b5162b279)
