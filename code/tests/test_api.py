"""
Automated tests for the prediction API itself, using FastAPI's TestClient.
This does NOT require the server to be running separately - pytest spins
the app up in-process, calls it directly, and checks the responses. This
is what a CI/CD pipeline would run automatically before allowing a new
container image to be deployed.

Run with:  pytest tests/test_api.py -v
(run from inside the 'code' folder)
"""

import os
import sys

# main.py loads model files using relative paths like "models/random_forest.pkl",
# so we switch into the 05_api folder before importing it, exactly as if
# uvicorn had been started from there.
API_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "05_api")
sys.path.insert(0, API_DIR)

import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

UNPROMISING_CUSTOMER = {
    "age": 41, "job": "admin.", "marital": "married", "education": "university.degree",
    "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
    "month": "may", "day_of_week": "mon", "duration": 250, "campaign": 1,
    "pdays": 999, "previous": 0, "poutcome": "nonexistent",
    "emp.var.rate": 1.1, "cons.price.idx": 93.99, "cons.conf.idx": -36.4,
    "euribor3m": 4.86, "nr.employed": 5191.0,
}

PROMISING_CUSTOMER = {
    "age": 30, "job": "student", "marital": "single", "education": "university.degree",
    "default": "no", "housing": "no", "loan": "no", "contact": "cellular",
    "month": "may", "day_of_week": "mon", "duration": 600, "campaign": 1,
    "pdays": 3, "previous": 1, "poutcome": "success",
    "emp.var.rate": -1.8, "cons.price.idx": 92.89, "cons.conf.idx": -46.2,
    "euribor3m": 1.3, "nr.employed": 5099.1,
}


def test_health_endpoint():
    """The health check ECS/App-Runner-style platforms use to know the
    container is alive must respond correctly."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200


def test_predict_returns_200_for_valid_input():
    response = client.post("/predict", json=UNPROMISING_CUSTOMER)
    assert response.status_code == 200


def test_predict_response_has_expected_fields():
    response = client.post("/predict", json=UNPROMISING_CUSTOMER)
    body = response.json()
    assert "subscription_probability" in body
    assert "recommendation" in body
    assert "threshold_used" in body


def test_predict_probability_is_valid_range():
    response = client.post("/predict", json=UNPROMISING_CUSTOMER)
    prob = response.json()["subscription_probability"]
    assert 0.0 <= prob <= 1.0


def test_predict_distinguishes_customer_profiles():
    """The core business-logic regression test: an engaged, previously
    successful customer should score meaningfully higher than an
    unremarkable, never-contacted one. If this fails, something in the
    model or the feature pipeline is broken, even if the API 'works'."""
    low = client.post("/predict", json=UNPROMISING_CUSTOMER).json()["subscription_probability"]
    high = client.post("/predict", json=PROMISING_CUSTOMER).json()["subscription_probability"]
    assert high > low, f"Expected promising customer ({high}) to score higher than unpromising ({low})"


def test_predict_rejects_missing_fields():
    """Sending an incomplete request should fail cleanly (422), not crash
    the server or silently return a nonsense prediction."""
    incomplete = {"age": 41}
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_predict_handles_unseen_category_gracefully():
    """A category value the model has never seen before (e.g. a brand new
    job title) should not crash the API - main.py is designed to fall back
    to a known category rather than error out."""
    customer = dict(UNPROMISING_CUSTOMER)
    customer["job"] = "this-job-title-does-not-exist-in-training-data"
    response = client.post("/predict", json=customer)
    assert response.status_code == 200
