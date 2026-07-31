# Bank Marketing Term Deposit Prediction — End-to-End MLOps Pipeline

A complete machine learning system that predicts whether a bank customer is likely to subscribe to a term deposit, built as a full production-style pipeline: data cleaning and feature engineering, model training and comparison, explainability, a containerized REST API with a staff-facing dashboard, and a live cloud deployment on AWS — with real MLOps tooling (experiment tracking, automated testing, CI/CD, and drift monitoring) wrapped around all of it.

---

## Overview

Given a customer's profile and campaign contact history, the system predicts the probability they will subscribe to a term deposit and returns a clear recommendation. The goal is to help a bank's call center prioritize which customers to contact, rather than calling everyone.

- **Problem type:** Binary classification
- **Dataset:** UCI Bank Marketing dataset (41,188 customer records)
- **Best model:** Random Forest (F1-score 0.643, ROC-AUC 0.947 on held-out test data)
- **Deployment:** Dockerized FastAPI service, deployed live on AWS (Amazon ECS)

---

## Features

- **Data pipeline** — cleaning, missing value handling, outlier capping, and 6 engineered features
- **Model comparison** — 5 models (Logistic Regression, KNN, Random Forest, XGBoost, Neural Network) with hyperparameter tuning and cross-validation
- **Explainability** — SHAP-based feature importance and prediction explanations
- **REST API** — FastAPI service with a `/predict` endpoint, interactive Swagger docs at `/docs`, and a health check at `/health`
- **Staff dashboard** — a clean, non-technical web UI at the root URL for entering customer details and viewing results visually
- **Containerized** — packaged with Docker for consistent behavior across environments
- **Cloud deployed** — live on AWS via Amazon ECS, backed by Amazon ECR for image storage
- **Experiment tracking** — MLflow logs every training run's parameters, metrics, and model artifacts
- **Automated retraining** — a single command retrains the full pipeline on any new dataset with a matching schema, with an automated quality gate before promoting a new model to production
- **Automated testing** — a pytest suite covering both the trained model and the live API
- **CI/CD** — GitHub Actions automatically retrains, tests, and builds the Docker image on every push
- **Monitoring** — prediction logging and statistical drift detection comparing live traffic to the training distribution

---

## Tech Stack

| Layer | Tools |
|---|---|
| Data & Modeling | Python, pandas, scikit-learn, XGBoost, SHAP |
| API | FastAPI, Uvicorn |
| Containerization | Docker |
| Cloud | AWS (ECS, ECR) |
| Experiment Tracking | MLflow |
| Testing | pytest |
| CI/CD | GitHub Actions |

---

## Project Structure

```
├── code/
│   ├── ml_pipeline_utils.py       # shared data cleaning & feature engineering
│   ├── 01_eda_feature_engineering.py
│   ├── 02_model_development.py
│   ├── 03_model_evaluation.py
│   ├── 04_error_analysis_and_shap.py
│   ├── retrain_pipeline.py        # MLflow-tracked automated retraining
│   ├── tests/                     # pytest suite (model + API)
│   ├── monitoring/                # drift detection
│   └── 05_api/
│       ├── main.py                # FastAPI application
│       ├── Dockerfile
│       └── static/dashboard.html  # staff-facing UI
├── .github/workflows/ci.yml       # CI/CD pipeline
├── data/                          # dataset (not committed — see .gitignore)
└── outputs/                       # trained models, metrics, figures
```

---

## Getting Started

### Prerequisites
- Python 3.11+
- Docker Desktop (for containerized deployment)
- An AWS account (for cloud deployment)

### Installation

```bash
git clone https://github.com/pasiuvi/bank-marketing-mlops.git
cd bank-marketing-mlops
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

### Run the pipeline

```bash
cd code
python 01_eda_feature_engineering.py
python 02_model_development.py
python 03_model_evaluation.py
python 04_error_analysis_and_shap.py
```

### Run the API locally

```bash
cd code/05_api
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Visit `http://127.0.0.1:8000` for the dashboard, or `http://127.0.0.1:8000/docs` for the interactive API documentation.

### Run with Docker

```bash
cd code/05_api
docker build -t bank-marketing-api .
docker run -d -p 8000:8000 --name bank-api bank-marketing-api
```

### Run the test suite

```bash
cd code
python -m pytest tests/ -v
```

### Retrain on new data

```bash
cd code
python retrain_pipeline.py --data path/to/new_dataset.csv
```

---

## Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | 0.896 | 0.524 | 0.833 | **0.643** | 0.947 |
| XGBoost | 0.865 | 0.453 | 0.928 | 0.608 | 0.951 |
| Logistic Regression | 0.856 | 0.432 | 0.888 | 0.581 | 0.932 |
| Neural Network | 0.911 | 0.638 | 0.494 | 0.557 | 0.932 |
| K-Nearest Neighbors | 0.906 | 0.618 | 0.438 | 0.512 | 0.891 |

Random Forest was selected as the production model for its strongest overall F1-score and its interpretability (feature importance and SHAP compatibility), which matters for explaining decisions in a regulated industry like banking.

---

## License

This project is provided for educational and portfolio purposes.
