"""
Question 1 - Task 6: Model Serving and API Development

A simple, real-time REST API that serves the final Random Forest model.
It takes a customer's raw details (the kind of information a bank's CRM
system would already have) and returns:
  - a probability that the customer will subscribe to a term deposit
  - a yes/no recommendation, using the tuned decision threshold from Task 4

Run locally with:
    uvicorn main:app --reload --port 8000

Then open http://127.0.0.1:8000/docs in a browser for an interactive
test page (this comes free with FastAPI, no extra setup needed).
"""

import json
import os
import csv
import time
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(
    title="Bank Term Deposit Prediction API",
    description="Predicts whether a customer is likely to subscribe to a term deposit.",
    version="1.0.0",
)

# ---------------------------------------------------------------
# LOAD MODEL + PREPROCESSING ARTIFACTS (done once, when the API starts)
# ---------------------------------------------------------------
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL = joblib.load(os.path.join(MODELS_DIR, "random_forest.pkl"))
SCALER = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
PIPELINE = joblib.load(os.path.join(MODELS_DIR, "feature_pipeline.pkl"))

with open(os.path.join(MODELS_DIR, "threshold_summary.json")) as f:
    THRESHOLD = json.load(f)["best_threshold"]

LABEL_ENCODERS = PIPELINE["label_encoders"]
ECON_SCALER = PIPELINE["econ_scaler"]
TOP_FEATURES = PIPELINE["top_features"]
AGE_BINS = PIPELINE["age_bins"]
AGE_LABELS = PIPELINE["age_labels"]


# ---------------------------------------------------------------
# REQUEST SCHEMA - the raw fields a CRM system would already have
# ---------------------------------------------------------------
class CustomerRequest(BaseModel):
    age: int = Field(..., example=41, description="Customer age in years")
    job: str = Field(..., example="admin.", description="Job type, e.g. admin., technician, retired, student")
    marital: str = Field(..., example="married", description="married, single, or divorced")
    education: str = Field(..., example="university.degree")
    default: str = Field(..., example="no", description="Has credit in default? yes/no/unknown")
    housing: str = Field(..., example="yes", description="Has a housing loan? yes/no/unknown")
    loan: str = Field(..., example="no", description="Has a personal loan? yes/no/unknown")
    contact: str = Field(..., example="cellular", description="cellular or telephone")
    month: str = Field(..., example="may")
    day_of_week: str = Field(..., example="mon")
    duration: float = Field(..., example=250, description="Last call duration in seconds")
    campaign: int = Field(..., example=1, description="Number of contacts in this campaign")
    pdays: int = Field(..., example=999, description="Days since last contact (999 = never contacted)")
    previous: int = Field(..., example=0, description="Number of contacts before this campaign")
    poutcome: str = Field(..., example="nonexistent", description="success, failure, or nonexistent")
    emp_var_rate: float = Field(..., example=1.1, alias="emp.var.rate")
    cons_price_idx: float = Field(..., example=93.99, alias="cons.price.idx")
    cons_conf_idx: float = Field(..., example=-36.4, alias="cons.conf.idx")
    euribor3m: float = Field(..., example=4.86)
    nr_employed: float = Field(..., example=5191.0, alias="nr.employed")

    class Config:
        populate_by_name = True


class PredictionResponse(BaseModel):
    subscription_probability: float
    recommendation: str
    threshold_used: float


def build_features(payload: CustomerRequest) -> pd.DataFrame:
    """Turns raw customer fields into the exact 18-feature, model-ready
    row the Random Forest model was trained on."""
    row = {
        "age": payload.age,
        "job": payload.job,
        "marital": payload.marital,
        "education": payload.education,
        "default": payload.default,
        "housing": payload.housing,
        "loan": payload.loan,
        "contact": payload.contact,
        "month": payload.month,
        "day_of_week": payload.day_of_week,
        "campaign": payload.campaign,
        "pdays": payload.pdays,
        "previous": payload.previous,
        "poutcome": payload.poutcome,
        "duration": payload.duration,
        "emp.var.rate": payload.emp_var_rate,
        "cons.price.idx": payload.cons_price_idx,
        "cons.conf.idx": payload.cons_conf_idx,
        "euribor3m": payload.euribor3m,
        "nr.employed": payload.nr_employed,
    }
    df = pd.DataFrame([row])

    # --- same feature engineering as script 01 ---
    df["was_contacted_before"] = (df["pdays"] != 999).astype(int)
    df["age_group"] = pd.cut(df["age"], bins=AGE_BINS, labels=AGE_LABELS)
    df["total_contacts"] = df["campaign"] + df["previous"]
    df["duration_per_contact"] = df["duration"] / df["campaign"].replace(0, 1)
    df["economic_pressure_index"] = ECON_SCALER.transform(
        df[["emp.var.rate", "cons.conf.idx", "euribor3m"]]
    ).mean(axis=1)
    df["previous_success"] = (df["poutcome"] == "success").astype(int)

    # --- encode categoricals using the SAME encoders fit during training ---
    for col, le in LABEL_ENCODERS.items():
        if col in df.columns:
            # unseen categories fall back to the most common training value,
            # so the API never crashes on an unexpected label
            df[col] = df[col].astype(str).apply(
                lambda v: v if v in le.classes_ else le.classes_[0]
            )
            df[col] = le.transform(df[col])

    # --- keep only the features the model was trained on, in the right order ---
    df_model = df[TOP_FEATURES]
    return df_model


@app.get("/", response_class=HTMLResponse)
def root():
    """Serves the staff-facing dashboard as the landing page. The raw API
    (for developers/other systems) is still fully available at /predict,
    and interactive API docs remain at /docs."""
    dashboard_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "dashboard.html")
    with open(dashboard_path) as f:
        return HTMLResponse(content=f.read())


LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "monitoring", "logs")
LOG_FILE = os.path.join(LOG_DIR, "prediction_log.csv")


def log_prediction(payload: "CustomerRequest", probability: float):
    """Appends every prediction to a local log file - this is the raw data
    the monitoring/check_drift.py script later analyses to detect data
    drift (has the customer mix changed?) and to track the model's real
    predicted-yes rate over time. In a full production system this would
    write to CloudWatch or a database instead of a local CSV, but the same
    principle applies: every prediction should be recorded somewhere."""
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        file_exists = os.path.exists(LOG_FILE)
        with open(LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "age", "job", "duration", "campaign",
                                  "poutcome", "euribor3m", "predicted_probability"])
            writer.writerow([
                time.strftime("%Y-%m-%d %H:%M:%S"), payload.age, payload.job,
                payload.duration, payload.campaign, payload.poutcome,
                payload.euribor3m, round(probability, 4),
            ])
    except Exception:
        pass  # monitoring must never break a live prediction request


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerRequest):
    try:
        X = build_features(payload)
        X_scaled = pd.DataFrame(SCALER.transform(X), columns=X.columns)
        prob = float(MODEL.predict_proba(X_scaled)[0, 1])
        recommendation = "yes - likely to subscribe, worth calling" if prob >= THRESHOLD else "no - unlikely to subscribe"
        log_prediction(payload, prob)
        return PredictionResponse(
            subscription_probability=round(prob, 4),
            recommendation=recommendation,
            threshold_used=THRESHOLD,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
