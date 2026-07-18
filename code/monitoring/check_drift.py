"""
Data Drift and Concept Drift Detection
========================================
Compares the customers the live API has actually been asked about
(monitoring/logs/prediction_log.csv, written automatically by main.py)
against the distribution of the original training data, and flags any
feature whose average has moved suspiciously far - a sign the type of
customer coming through the pipeline has changed (data drift), which is
exactly the kind of check the coursework brief asks for under "Monitoring,
Maintenance, and Retraining".

Run with (from the 'code' folder):
    python monitoring/check_drift.py
"""

import os
import pandas as pd
import numpy as np
from scipy import stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(BASE_DIR, "logs", "prediction_log.csv")
TRAINING_DATA = os.path.join(os.path.dirname(BASE_DIR), "..", "data", "bank-additional-full.csv")

NUMERIC_FEATURES_TO_CHECK = ["age", "duration", "campaign", "euribor3m"]
DRIFT_THRESHOLD_PVALUE = 0.05  # standard significance level for a KS test


def main():
    if not os.path.exists(LOG_FILE):
        print("No prediction log found yet. Send some requests to the API first, "
              "then run this script again. (Run test_api.py or use /docs to "
              "generate some log entries.)")
        return

    if not os.path.exists(TRAINING_DATA):
        print(f"Training data not found at {TRAINING_DATA} - cannot compare against a baseline.")
        return

    log_df = pd.read_csv(LOG_FILE)
    train_df = pd.read_csv(TRAINING_DATA, sep=";")

    print(f"\n{'='*60}\nDRIFT CHECK\n{'='*60}")
    print(f"Live prediction log entries: {len(log_df)}")
    print(f"Training data baseline rows: {len(train_df)}\n")

    if len(log_df) < 20:
        print("Fewer than 20 logged predictions so far - drift statistics "
              "will not be reliable yet. Send more requests through the API "
              "and re-run this check later. Showing results anyway for "
              "demonstration purposes:\n")

    any_drift = False
    print(f"{'Feature':<15}{'Train Mean':>12}{'Live Mean':>12}{'KS p-value':>13}  Status")
    print("-" * 65)

    for col in NUMERIC_FEATURES_TO_CHECK:
        train_vals = train_df[col].dropna()
        live_vals = log_df[col].dropna()
        if len(live_vals) < 2:
            continue

        ks_stat, p_value = stats.ks_2samp(train_vals, live_vals)
        drifted = p_value < DRIFT_THRESHOLD_PVALUE
        any_drift = any_drift or drifted
        status = "** DRIFT DETECTED **" if drifted else "OK"

        print(f"{col:<15}{train_vals.mean():>12.2f}{live_vals.mean():>12.2f}{p_value:>13.4f}  {status}")

    # Concept-drift-style check: is the model's own predicted-yes rate
    # (using the deployed threshold) drifting away from what training data
    # would suggest is normal, based purely on recent live traffic
    if "predicted_probability" in log_df.columns and len(log_df) >= 5:
        recent_avg_prob = log_df["predicted_probability"].tail(50).mean()
        print(f"\nRecent average predicted probability (last up to 50 requests): {recent_avg_prob:.4f}")
        print("Historical base rate of actual subscriptions in training data: "
              f"{(train_df['y'] == 'yes').mean():.4f}")
        print("A recent average predicted probability drifting far from the "
              "historical base rate over time (weeks/months, not a handful "
              "of test calls) would be a signal worth investigating for "
              "concept drift.")

    print(f"\n{'='*60}")
    if any_drift:
        print("RESULT: Drift detected in at least one feature. Recommend "
              "reviewing recent traffic and considering a retrain via "
              "retrain_pipeline.py on more recent data.")
    else:
        print("RESULT: No significant drift detected against the training baseline.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
