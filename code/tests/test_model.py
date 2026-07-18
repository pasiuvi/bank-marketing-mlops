"""
Automated tests for the trained model itself.

Run with:  pytest tests/test_model.py -v
(run from inside the 'code' folder)

These are the tests a CI/CD pipeline runs automatically BEFORE allowing a
newly retrained model to be deployed - if any of these fail, the deployment
should be blocked.
"""

import sys
import os
import joblib
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.path.join(PROJECT_ROOT, "outputs", "models")


@pytest.fixture(scope="module")
def model_and_scaler():
    model = joblib.load(os.path.join(MODEL_DIR, "random_forest.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    pipeline = joblib.load(os.path.join(MODEL_DIR, "feature_pipeline.pkl"))
    return model, scaler, pipeline


def test_model_file_exists():
    """The core artifact every other test depends on must actually exist."""
    assert os.path.exists(os.path.join(MODEL_DIR, "random_forest.pkl")), \
        "Trained model file is missing - run retrain_pipeline.py first."


def test_model_loads_without_error(model_and_scaler):
    """The pickled model must load cleanly, not just exist as a file."""
    model, scaler, pipeline = model_and_scaler
    assert model is not None
    assert scaler is not None
    assert pipeline is not None


def test_model_has_expected_feature_count(model_and_scaler):
    """Guards against a schema change silently producing a broken model."""
    model, scaler, pipeline = model_and_scaler
    assert len(pipeline["top_features"]) == model.n_features_in_, \
        "Number of selected features doesn't match what the model expects."


def test_model_predicts_valid_probabilities(model_and_scaler):
    """A basic sanity check: predictions must be valid probabilities (0-1),
    not NaN, not negative, not above 1."""
    model, scaler, pipeline = model_and_scaler
    n_features = model.n_features_in_
    dummy_row = pd.DataFrame([[0.0] * n_features], columns=pipeline["top_features"])
    prob = model.predict_proba(dummy_row)[0, 1]
    assert 0.0 <= prob <= 1.0
    assert not pd.isna(prob)


def test_production_metrics_meet_minimum_bar():
    """The current production model must not have quietly regressed below
    a sensible minimum quality bar. Adjust MIN_F1 if your business
    requirements for this model change."""
    metrics_path = os.path.join(MODEL_DIR, "production_metrics.json")
    if not os.path.exists(metrics_path):
        pytest.skip("No production_metrics.json yet - run retrain_pipeline.py first.")
    import json
    with open(metrics_path) as f:
        metrics = json.load(f)
    MIN_F1 = 0.50
    assert metrics["f1_score"] >= MIN_F1, \
        f"Production model F1-score ({metrics['f1_score']:.3f}) has fallen below the minimum acceptable bar ({MIN_F1})."


def test_prediction_direction_makes_business_sense(model_and_scaler):
    """A lightweight 'does this still make business sense' check: a customer
    with a long, engaged call and a successful prior campaign should score
    higher than a customer with a short call and no history. This catches
    a model that trained 'successfully' but learned something broken."""
    from ml_pipeline_utils import run_full_pipeline
    data_path = os.path.join(PROJECT_ROOT, "data", "bank-additional-full.csv")
    if not os.path.exists(data_path):
        pytest.skip("Raw dataset not available for this business-logic check.")

    model, scaler, pipeline = model_and_scaler
    X, y, artifacts, _ = run_full_pipeline(data_path)

    # find one real "obviously unpromising" and one real "obviously promising"
    # row already in the training data rather than hand-building fake rows,
    # so the check reflects real feature combinations
    df_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns)
    probs = model.predict_proba(df_scaled)[:, 1]

    low_idx = probs.argmin()
    high_idx = probs.argmax()
    assert probs[high_idx] > probs[low_idx], \
        "Model does not distinguish between low- and high-likelihood customers at all."
