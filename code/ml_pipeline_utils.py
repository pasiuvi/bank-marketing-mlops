"""
Shared ML pipeline logic for the Bank Marketing project.

This module holds the cleaning and feature-engineering steps as reusable
functions, so the original coursework scripts (01_eda_feature_engineering.py)
and the new automated retrain_pipeline.py both call the SAME logic instead
of maintaining two separate copies. This is standard industry practice:
one source of truth for how raw data becomes model-ready data.

If your lecturer hands you a NEW dataset at viva with the SAME columns as
bank-additional-full.csv, this module (via retrain_pipeline.py) will clean
it, engineer the same features, and retrain the model on it automatically.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

REQUIRED_COLUMNS = [
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "duration", "campaign", "pdays",
    "previous", "poutcome", "emp.var.rate", "cons.price.idx",
    "cons.conf.idx", "euribor3m", "nr.employed", "y",
]

AGE_BINS = [0, 25, 35, 45, 55, 65, 100]
AGE_LABELS = ["<=25", "26-35", "36-45", "46-55", "56-65", "65+"]


def validate_schema(df: pd.DataFrame) -> None:
    """Checks the incoming dataset has the columns this pipeline expects.
    Raises a clear error immediately rather than failing confusingly later,
    which matters if a lecturer hands over an unfamiliar file at viva."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}. "
            f"This pipeline is built for the Bank Marketing schema "
            f"(same columns as the UCI bank-additional-full.csv dataset). "
            f"A dataset with a different schema would need the feature "
            f"engineering step in this module adjusted first."
        )


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Removes duplicates, fixes 'unknown' categorical values, caps
    extreme outliers. Same logic as script 01, extracted for reuse."""
    df_clean = df.drop_duplicates().copy()

    unknown_cols = [c for c in df_clean.columns
                     if (df_clean[c] == "unknown").any()]
    for col in unknown_cols:
        df_clean[col] = df_clean[col].replace("unknown", np.nan)
        mode_val = df_clean[col].mode()[0]
        df_clean[col] = df_clean[col].fillna(mode_val)

    for col in ["campaign", "duration"]:
        q1, q3 = df_clean[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        upper = q3 + 3 * iqr
        df_clean[col] = np.where(df_clean[col] > upper, upper, df_clean[col])

    return df_clean


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds the 6 engineered features used throughout this project."""
    df = df.copy()
    df["was_contacted_before"] = (df["pdays"] != 999).astype(int)
    df["age_group"] = pd.cut(df["age"], bins=AGE_BINS, labels=AGE_LABELS)
    df["total_contacts"] = df["campaign"] + df["previous"]
    df["duration_per_contact"] = df["duration"] / df["campaign"].replace(0, 1)

    scaler_econ = StandardScaler()
    econ_scaled = scaler_econ.fit_transform(
        df[["emp.var.rate", "cons.conf.idx", "euribor3m"]])
    df["economic_pressure_index"] = econ_scaled.mean(axis=1)

    df["previous_success"] = (df["poutcome"] == "success").astype(int)
    return df, scaler_econ


def encode_and_select(df: pd.DataFrame, top_n: int = 18):
    """Label-encodes categoricals, fits a quick Random Forest purely to
    rank feature importance, and returns the top N features selected."""
    df_model = df.copy()
    df_model["y"] = (df_model["y"] == "yes").astype(int)

    cat_cols = df_model.select_dtypes(include=["object", "category"]).columns.tolist()
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col].astype(str))
        label_encoders[col] = le

    X = df_model.drop(columns=["y"])
    y = df_model["y"]

    rf_selector = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf_selector.fit(X, y)
    importances = pd.Series(rf_selector.feature_importances_, index=X.columns)
    top_features = importances.sort_values(ascending=False).head(top_n).index.tolist()

    return X[top_features], y, label_encoders, top_features


def run_full_pipeline(csv_path: str, sep: str = ";"):
    """One call that takes a raw CSV path and returns fully model-ready
    (X, y) plus every artifact needed to reproduce this transformation on
    new data later (label encoders, econ scaler, selected feature list)."""
    df = pd.read_csv(csv_path, sep=sep)
    validate_schema(df)
    df_clean = clean_data(df)
    df_features, econ_scaler = engineer_features(df_clean)
    X, y, label_encoders, top_features = encode_and_select(df_features)
    artifacts = {
        "label_encoders": label_encoders,
        "econ_scaler": econ_scaler,
        "top_features": top_features,
        "age_bins": AGE_BINS,
        "age_labels": AGE_LABELS,
    }
    return X, y, artifacts, df_clean.shape[0]
