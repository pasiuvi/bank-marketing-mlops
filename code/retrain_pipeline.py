"""
Automated Retraining Pipeline with MLflow Experiment Tracking
================================================================
This is the "industry level" MLOps piece: a single command that takes ANY
dataset with the same schema as the bank marketing data (including a brand
new one handed over at viva), retrains the model on it, tracks the full
experiment (parameters, metrics, the model artifact itself) in MLflow, and
only promotes the new model to "production" (the files the live API
actually uses) if it performs at least as well as the current one. This
covers, in one script: data versioning, model versioning, experiment
tracking, and an automated testing/deployment gate.

USAGE
-----
Retrain on the original dataset (default):
    python retrain_pipeline.py

Retrain on a NEW dataset (e.g. one given at viva), same column schema:
    python retrain_pipeline.py --data "C:\\path\\to\\new_dataset.csv"

View the experiment tracking dashboard (run this in a separate terminal):
    mlflow ui
    then open http://127.0.0.1:5000 in a browser
"""

import argparse
import json
import os
import shutil
import time
import warnings
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score)

from ml_pipeline_utils import run_full_pipeline

warnings.filterwarnings("ignore")

PROD_MODEL_DIR = "../outputs/models"
API_MODEL_DIR = "05_api/models"
MLFLOW_EXPERIMENT_NAME = "bank-marketing-term-deposit"
PROD_METRICS_FILE = f"{PROD_MODEL_DIR}/production_metrics.json"


def get_current_production_f1():
    """Reads the F1-score of whatever model is currently deployed, so a
    newly retrained model can be compared against it before replacing it."""
    if os.path.exists(PROD_METRICS_FILE):
        with open(PROD_METRICS_FILE) as f:
            return json.load(f).get("f1_score", 0.0)
    return 0.0  # no production model yet -> anything trained beats "nothing"


def main():
    parser = argparse.ArgumentParser(description="Retrain the term-deposit model on any compatible dataset.")
    parser.add_argument("--data", default="../data/bank-additional-full.csv",
                         help="Path to the CSV file to train on (same schema as bank-additional-full.csv)")
    parser.add_argument("--sep", default=";", help="CSV delimiter (default ';' matching the UCI file)")
    parser.add_argument("--force-promote", action="store_true",
                         help="Promote the new model even if it doesn't beat the current one (for testing)")
    args = parser.parse_args()

    print(f"\n{'='*60}\nRETRAINING PIPELINE STARTED\nDataset: {args.data}\n{'='*60}\n")

    # ---------------------------------------------------------------
    # 1. DATA VERSIONING: tag this run with which exact file was used
    # ---------------------------------------------------------------
    data_version_tag = f"{os.path.basename(args.data)}_{int(os.path.getmtime(args.data))}"
    print(f"Data version tag: {data_version_tag}")

    # ---------------------------------------------------------------
    # 2. RUN THE SHARED CLEANING / FEATURE ENGINEERING PIPELINE
    # ---------------------------------------------------------------
    t0 = time.time()
    X, y, artifacts, n_rows = run_full_pipeline(args.data, sep=args.sep)
    prep_time = time.time() - t0
    print(f"Prepared {n_rows} rows, {X.shape[1]} features, in {prep_time:.1f}s")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    # ---------------------------------------------------------------
    # 3. EXPERIMENT TRACKING: everything below is logged to MLflow
    # ---------------------------------------------------------------
    mlflow.set_tracking_uri("sqlite:///../mlflow.db")
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"retrain_{int(time.time())}") as run:
        # log which data version and params this run used
        mlflow.set_tag("data_version", data_version_tag)
        mlflow.set_tag("data_source", args.data)
        mlflow.log_param("n_rows", n_rows)
        mlflow.log_param("n_features", X.shape[1])

        rf_params = {
            "n_estimators": 250,
            "max_depth": 16,
            "min_samples_leaf": 1,
            "class_weight": "balanced",
            "random_state": 42,
        }
        mlflow.log_params(rf_params)

        print("Training Random Forest...")
        model = RandomForestClassifier(**rf_params)
        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "pr_auc": average_precision_score(y_test, y_prob),
        }
        mlflow.log_metrics(metrics)
        print("\nTest set metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

        # log the model artifact itself into MLflow's own versioned store
        mlflow.sklearn.log_model(model, "model")
        run_id = run.info.run_id
        print(f"\nMLflow run ID: {run_id}")
        print(f"View this experiment with: mlflow ui  (then open http://127.0.0.1:5000)")

        # -----------------------------------------------------------
        # 4. AUTOMATED TESTING GATE: only promote if genuinely better
        # -----------------------------------------------------------
        current_f1 = get_current_production_f1()
        new_f1 = metrics["f1_score"]
        promote = args.force_promote or (new_f1 >= current_f1)

        mlflow.set_tag("promoted_to_production", str(promote))
        print(f"\nCurrent production F1: {current_f1:.4f}  |  New model F1: {new_f1:.4f}")

        if promote:
            print("PASSED quality gate -> promoting new model to production.")
            os.makedirs(PROD_MODEL_DIR, exist_ok=True)
            joblib.dump(model, f"{PROD_MODEL_DIR}/random_forest.pkl")
            joblib.dump(scaler, f"{PROD_MODEL_DIR}/scaler.pkl")
            joblib.dump({
                "label_encoders": artifacts["label_encoders"],
                "econ_scaler": artifacts["econ_scaler"],
                "top_features": artifacts["top_features"],
                "age_bins": artifacts["age_bins"],
                "age_labels": artifacts["age_labels"],
            }, f"{PROD_MODEL_DIR}/feature_pipeline.pkl")

            # simple threshold: default 0.5 for a freshly retrained model;
            # a full threshold search (as in script 03) can be re-run separately
            with open(f"{PROD_MODEL_DIR}/threshold_summary.json", "w") as f:
                json.dump({"best_model": "Random Forest", "best_threshold": 0.5,
                           "f1_default_threshold": new_f1}, f, indent=2)
            with open(PROD_METRICS_FILE, "w") as f:
                json.dump({**metrics, "data_version": data_version_tag,
                           "mlflow_run_id": run_id, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)

            # also refresh the copies the API/Docker image actually loads
            if os.path.isdir(API_MODEL_DIR):
                for fname in ["random_forest.pkl", "scaler.pkl", "feature_pipeline.pkl"]:
                    shutil.copy(f"{PROD_MODEL_DIR}/{fname}", f"{API_MODEL_DIR}/{fname}")
                shutil.copy(f"{PROD_MODEL_DIR}/threshold_summary.json", f"{API_MODEL_DIR}/threshold_summary.json")
                print(f"Also refreshed model files in {API_MODEL_DIR}/ "
                      f"(rebuild the Docker image to deploy this version).")
        else:
            print("DID NOT beat current production model -> keeping the existing deployed model unchanged.")

    print(f"\n{'='*60}\nRETRAINING PIPELINE FINISHED\n{'='*60}\n")


if __name__ == "__main__":
    main()
