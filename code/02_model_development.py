"""
Question 1 - Task 3: Model Development and Optimization
Bank Marketing Dataset (UCI)

Trains and tunes 5 models from different categories:
 1. Logistic Regression        (linear model)
 2. K-Nearest Neighbours       (distance-based model)
 3. Random Forest              (tree-based model)
 4. XGBoost                    (ensemble boosting model)
 5. Artificial Neural Network  (deep learning model, via MLPClassifier)

Note on method: hyperparameter search is run on a stratified subsample of
the training data (to keep tuning time reasonable), then the winning
configuration is refit on the FULL training set. This is a standard and
practical approach when compute resources are limited, and is reported
transparently in the write-up rather than hidden.

Class imbalance is handled using class-weighting (class_weight="balanced"
for Logistic Regression / Random Forest, scale_pos_weight for XGBoost)
instead of oversampling, to keep training times sensible on this dataset
size. Threshold tuning is applied later in the evaluation script.
"""

import pandas as pd
import numpy as np
import time
import json
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

RESULTS = {}
MODEL_DIR = "../outputs/models"
import os
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------------------------------------------------------
# 1. LOAD FEATURE-ENGINEERED DATA (produced by script 01)
# ---------------------------------------------------------------
X = pd.read_csv("../data/X_features.csv")
y = pd.read_csv("../data/y_target.csv").squeeze()
print("Feature matrix:", X.shape, "| Target:", y.shape)

# ---------------------------------------------------------------
# 2. TRAIN / TEST SPLIT (stratified, since target is imbalanced)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Train:", X_train.shape, "Test:", X_test.shape)

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")

# small stratified subsample used ONLY for hyperparameter search (speed)
X_sub, _, y_sub, _ = train_test_split(
    X_train_scaled, y_train, train_size=6000, stratify=y_train, random_state=42
)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()


def log_result(name, params, search_time, cv_score, fit_time):
    RESULTS[name] = {
        "best_params": {k: str(v) for k, v in params.items()},
        "cv_f1_score_on_subsample": round(float(cv_score), 4),
        "search_time_sec": round(search_time, 1),
        "final_fit_time_sec": round(fit_time, 1),
    }
    print(f"\n{name}: CV F1 (subsample) = {cv_score:.4f} | params = {params}")
    print(f"  search time = {search_time:.1f}s | final fit time = {fit_time:.1f}s")


# ---------------------------------------------------------------
# MODEL 1: LOGISTIC REGRESSION (linear model)
# ---------------------------------------------------------------
t0 = time.time()
param_grid_lr = {"C": [0.01, 0.1, 1, 10], "class_weight": ["balanced"]}
search_lr = RandomizedSearchCV(LogisticRegression(max_iter=500, random_state=42),
                                param_grid_lr, n_iter=4, cv=cv, scoring="f1", random_state=42)
search_lr.fit(X_sub, y_sub)
search_time = time.time() - t0
t1 = time.time()
final_lr = LogisticRegression(max_iter=500, random_state=42, **search_lr.best_params_)
final_lr.fit(X_train_scaled, y_train)
log_result("Logistic Regression", search_lr.best_params_, search_time, search_lr.best_score_, time.time() - t1)
joblib.dump(final_lr, f"{MODEL_DIR}/logistic_regression.pkl")

# ---------------------------------------------------------------
# MODEL 2: K-NEAREST NEIGHBOURS (distance-based model)
# ---------------------------------------------------------------
t0 = time.time()
param_dist_knn = {"n_neighbors": [7, 11, 15, 21], "weights": ["uniform", "distance"]}
search_knn = RandomizedSearchCV(KNeighborsClassifier(), param_dist_knn,
                                 n_iter=4, cv=cv, scoring="f1", random_state=42)
search_knn.fit(X_sub, y_sub)
search_time = time.time() - t0
t1 = time.time()
final_knn = KNeighborsClassifier(**search_knn.best_params_)
final_knn.fit(X_train_scaled, y_train)
log_result("K-Nearest Neighbors", search_knn.best_params_, search_time, search_knn.best_score_, time.time() - t1)
joblib.dump(final_knn, f"{MODEL_DIR}/knn.pkl")

# ---------------------------------------------------------------
# MODEL 3: RANDOM FOREST (tree-based model)
# ---------------------------------------------------------------
t0 = time.time()
param_dist_rf = {
    "n_estimators": [150, 250],
    "max_depth": [10, 16, None],
    "min_samples_leaf": [1, 3],
    "class_weight": ["balanced"],
}
search_rf = RandomizedSearchCV(RandomForestClassifier(random_state=42),
                                param_dist_rf, n_iter=6, cv=cv, scoring="f1", random_state=42)
search_rf.fit(X_sub, y_sub)
search_time = time.time() - t0
t1 = time.time()
final_rf = RandomForestClassifier(random_state=42, **search_rf.best_params_)
final_rf.fit(X_train_scaled, y_train)
log_result("Random Forest", search_rf.best_params_, search_time, search_rf.best_score_, time.time() - t1)
joblib.dump(final_rf, f"{MODEL_DIR}/random_forest.pkl")

# ---------------------------------------------------------------
# MODEL 4: XGBOOST (ensemble boosting model)
# ---------------------------------------------------------------
t0 = time.time()
param_dist_xgb = {
    "n_estimators": [150, 250],
    "max_depth": [3, 4, 5],
    "learning_rate": [0.03, 0.05, 0.1],
}
search_xgb = RandomizedSearchCV(
    XGBClassifier(random_state=42, eval_metric="logloss", scale_pos_weight=pos_weight),
    param_dist_xgb, n_iter=6, cv=cv, scoring="f1", random_state=42)
search_xgb.fit(X_sub, y_sub)
search_time = time.time() - t0
t1 = time.time()
final_xgb = XGBClassifier(random_state=42, eval_metric="logloss",
                           scale_pos_weight=pos_weight, **search_xgb.best_params_)
final_xgb.fit(X_train_scaled, y_train)
log_result("XGBoost", search_xgb.best_params_, search_time, search_xgb.best_score_, time.time() - t1)
joblib.dump(final_xgb, f"{MODEL_DIR}/xgboost.pkl")

# ---------------------------------------------------------------
# MODEL 5: ARTIFICIAL NEURAL NETWORK (deep learning model)
# ---------------------------------------------------------------
t0 = time.time()
param_dist_ann = {
    "hidden_layer_sizes": [(64,), (64, 32)],
    "alpha": [0.0001, 0.001],
}
search_ann = RandomizedSearchCV(
    MLPClassifier(max_iter=150, early_stopping=True, random_state=42),
    param_dist_ann, n_iter=4, cv=cv, scoring="f1", random_state=42)
search_ann.fit(X_sub, y_sub)
search_time = time.time() - t0
t1 = time.time()
final_ann = MLPClassifier(max_iter=150, early_stopping=True, random_state=42, **search_ann.best_params_)
final_ann.fit(X_train_scaled, y_train)
log_result("Neural Network (ANN)", search_ann.best_params_, search_time, search_ann.best_score_, time.time() - t1)
joblib.dump(final_ann, f"{MODEL_DIR}/ann.pkl")

# ---------------------------------------------------------------
# SAVE TUNING SUMMARY + SPLITS FOR EVALUATION SCRIPT
# ---------------------------------------------------------------
with open("../outputs/tuning_results.json", "w") as f:
    json.dump(RESULTS, f, indent=2, default=str)

X_train_scaled.to_csv("../data/X_train_scaled.csv", index=False)
y_train.to_csv("../data/y_train.csv", index=False)
X_test_scaled.to_csv("../data/X_test_scaled.csv", index=False)
y_test.to_csv("../data/y_test.csv", index=False)

print("\nAll 5 models trained, tuned, and saved to outputs/models/")
print("Task 3 (model development) script finished successfully.")
