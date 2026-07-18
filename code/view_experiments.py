"""
View MLflow experiment tracking results directly, without needing the
'mlflow ui' web dashboard. Useful as a reliable backup if the web
dashboard has any environment-specific issues (it needs a local web
server, which occasionally behaves differently across Windows setups).

This proves the exact same thing the dashboard would: that every
training run's parameters and metrics were genuinely logged.

Run with (from the 'code' folder):
    python view_experiments.py
"""

import mlflow
import pandas as pd

pd.set_option("display.width", 150)
pd.set_option("display.max_columns", None)

mlflow.set_tracking_uri("sqlite:///../mlflow.db")

runs = mlflow.search_runs(experiment_names=["bank-marketing-term-deposit"])

if runs.empty:
    print("No experiment runs found yet. Run retrain_pipeline.py first.")
else:
    print(f"\nFound {len(runs)} training run(s):\n")
    display_cols = [c for c in [
        "run_id", "start_time",
        "metrics.f1_score", "metrics.accuracy", "metrics.precision",
        "metrics.recall", "metrics.roc_auc", "metrics.pr_auc",
        "params.n_estimators", "params.max_depth",
        "tags.data_version", "tags.promoted_to_production",
    ] if c in runs.columns]
    print(runs[display_cols].to_string(index=False))
    print(f"\nBest F1-score run: {runs.loc[runs['metrics.f1_score'].idxmax(), 'run_id']}")
