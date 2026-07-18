"""
Question 1 - Task 4 (error analysis support) and Task 5 (Explainability)
Bank Marketing Dataset (UCI)

Part A: Detailed error analysis on the best model (Random Forest, tuned
        threshold), looking at what kinds of customers get misclassified.
Part B: SHAP explainability - which features actually drive predictions,
        and in which direction.
"""

import pandas as pd
import numpy as np
import joblib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

FIG_DIR = "../outputs/figures"

# ---------------------------------------------------------------
# LOAD MODEL + TEST DATA
# ---------------------------------------------------------------
best_model = joblib.load("../outputs/models/random_forest.pkl")
X_test = pd.read_csv("../data/X_test_scaled.csv")
y_test = pd.read_csv("../data/y_test.csv").squeeze()

with open("../outputs/threshold_summary.json") as f:
    thresh_info = json.load(f)
best_threshold = thresh_info["best_threshold"]

y_prob = best_model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= best_threshold).astype(int)

# ---------------------------------------------------------------
# PART A: ERROR ANALYSIS
# ---------------------------------------------------------------
df_err = X_test.copy()
df_err["actual"] = y_test.values
df_err["predicted"] = y_pred
df_err["probability"] = y_prob

df_err["outcome"] = np.select(
    [
        (df_err.actual == 1) & (df_err.predicted == 1),
        (df_err.actual == 0) & (df_err.predicted == 0),
        (df_err.actual == 0) & (df_err.predicted == 1),
        (df_err.actual == 1) & (df_err.predicted == 0),
    ],
    ["True Positive", "True Negative", "False Positive", "False Negative"],
    default="Unknown",
)

print(df_err["outcome"].value_counts())
print("\n")

fp = df_err[df_err.outcome == "False Positive"]
fn = df_err[df_err.outcome == "False Negative"]
tp = df_err[df_err.outcome == "True Positive"]
tn = df_err[df_err.outcome == "True Negative"]

# Compare average feature values between error groups and correct groups
compare_cols = ["age", "duration", "duration_per_contact", "campaign",
                 "total_contacts", "economic_pressure_index", "previous_success",
                 "was_contacted_before"]
compare_cols = [c for c in compare_cols if c in df_err.columns]

summary = pd.DataFrame({
    "False Negative (missed sale)": fn[compare_cols].mean(),
    "True Positive (correctly caught)": tp[compare_cols].mean(),
    "False Positive (wasted call)": fp[compare_cols].mean(),
    "True Negative (correctly skipped)": tn[compare_cols].mean(),
})
print(summary.round(3))
summary.round(3).to_csv("../outputs/error_analysis_summary.csv")

# probability distribution for each outcome type
plt.figure(figsize=(8, 5))
for outcome, color in zip(["True Positive", "False Negative", "False Positive", "True Negative"],
                           ["#55A868", "#C44E52", "#DD8452", "#4C72B0"]):
    subset = df_err[df_err.outcome == outcome]["probability"]
    plt.hist(subset, bins=25, alpha=0.5, label=outcome, color=color, density=True)
plt.axvline(best_threshold, color="black", linestyle="--", label=f"Threshold = {best_threshold:.2f}")
plt.xlabel("Predicted probability of subscribing")
plt.ylabel("Density")
plt.title("Predicted Probability Distribution by Outcome Type")
plt.legend()
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/14_error_probability_distribution.png", dpi=150)
plt.close()

error_counts = df_err["outcome"].value_counts()
error_counts.to_csv("../outputs/error_counts.csv")

plt.figure(figsize=(6, 5))
error_counts.reindex(["True Positive", "True Negative", "False Positive", "False Negative"]).plot(
    kind="bar", color=["#55A868", "#4C72B0", "#DD8452", "#C44E52"])
plt.title("Prediction Outcome Breakdown (Random Forest, tuned threshold)")
plt.ylabel("Number of customers")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/15_error_breakdown.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# PART B: SHAP EXPLAINABILITY
# ---------------------------------------------------------------
# use a sample of the test set for speed (SHAP on the full 8236 rows with
# a 150-tree forest is slow on a single CPU)
sample_idx = X_test.sample(n=1500, random_state=42).index
X_shap = X_test.loc[sample_idx]

explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_shap)

# shap_values can be a list [class0, class1] for older shap/sklearn RF combos
if isinstance(shap_values, list):
    shap_values_pos = shap_values[1]
else:
    # newer shap versions return array shaped (n_samples, n_features, n_classes)
    if shap_values.ndim == 3:
        shap_values_pos = shap_values[:, :, 1]
    else:
        shap_values_pos = shap_values

plt.figure()
shap.summary_plot(shap_values_pos, X_shap, show=False, max_display=15)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/16_shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure()
shap.summary_plot(shap_values_pos, X_shap, plot_type="bar", show=False, max_display=15)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/17_shap_importance_bar.png", dpi=150, bbox_inches="tight")
plt.close()

# mean absolute SHAP value per feature -> table for the report
mean_abs_shap = pd.Series(np.abs(shap_values_pos).mean(axis=0), index=X_shap.columns)
mean_abs_shap = mean_abs_shap.sort_values(ascending=False)
print("\nTop 10 features by mean |SHAP value|:")
print(mean_abs_shap.head(10))
mean_abs_shap.to_csv("../outputs/shap_feature_importance.csv")

print("\nTask 4 (error analysis) and Task 5 (SHAP) script finished successfully.")
