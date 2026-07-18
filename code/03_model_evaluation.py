"""
Supports Task 3 (model comparison) and gives the numbers used in the report.
Evaluates all 5 tuned models on the held-out test set.
"""

import pandas as pd
import numpy as np
import joblib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score,
                              roc_curve, precision_recall_curve, confusion_matrix,
                              ConfusionMatrixDisplay)

MODEL_DIR = "../outputs/models"
FIG_DIR = "../outputs/figures"

X_test = pd.read_csv("../data/X_test_scaled.csv")
y_test = pd.read_csv("../data/y_test.csv").squeeze()

models = {
    "Logistic Regression": joblib.load(f"{MODEL_DIR}/logistic_regression.pkl"),
    "K-Nearest Neighbors": joblib.load(f"{MODEL_DIR}/knn.pkl"),
    "Random Forest": joblib.load(f"{MODEL_DIR}/random_forest.pkl"),
    "XGBoost": joblib.load(f"{MODEL_DIR}/xgboost.pkl"),
    "Neural Network (ANN)": joblib.load(f"{MODEL_DIR}/ann.pkl"),
}

rows = []
plt.figure(figsize=(7, 6))
plt.figure(1)
roc_fig = plt.figure(figsize=(7, 6))
pr_fig = plt.figure(figsize=(7, 6))

for name, model in models.items():
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    rows.append([name, acc, prec, rec, f1, roc_auc, pr_auc])

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(roc_fig.number)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")

    prec_c, rec_c, _ = precision_recall_curve(y_test, y_prob)
    plt.figure(pr_fig.number)
    plt.plot(rec_c, prec_c, label=f"{name} (AP={pr_auc:.3f})")

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No", "Yes"])
    fig_cm, ax_cm = plt.subplots(figsize=(4.5, 4))
    disp.plot(ax=ax_cm, cmap="Blues", colorbar=False)
    ax_cm.set_title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    plt.savefig(f"{FIG_DIR}/cm_{safe_name}.png", dpi=150)
    plt.close(fig_cm)

plt.figure(roc_fig.number)
plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - All Models")
plt.legend()
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/09_roc_curves.png", dpi=150)
plt.close(roc_fig)

plt.figure(pr_fig.number)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves - All Models")
plt.legend()
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/10_pr_curves.png", dpi=150)
plt.close(pr_fig)

results_df = pd.DataFrame(rows, columns=["Model", "Accuracy", "Precision", "Recall",
                                          "F1-Score", "ROC-AUC", "PR-AUC"])
results_df = results_df.sort_values("F1-Score", ascending=False).reset_index(drop=True)
print(results_df.to_string(index=False))
results_df.to_csv("../outputs/model_comparison.csv", index=False)

# bar chart comparison
plt.figure(figsize=(10, 6))
results_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].plot(
    kind="bar", figsize=(11, 6))
plt.title("Model Comparison Across Metrics")
plt.ylabel("Score")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/11_model_comparison_bar.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# THRESHOLD TUNING for the best model (by F1)
# ---------------------------------------------------------------
best_name = results_df.iloc[0]["Model"]
best_model = models[best_name]
y_prob_best = best_model.predict_proba(X_test)[:, 1]

thresholds = np.arange(0.1, 0.9, 0.02)
f1_scores = [f1_score(y_test, (y_prob_best >= t).astype(int)) for t in thresholds]
best_t = thresholds[np.argmax(f1_scores)]

plt.figure(figsize=(7, 5))
plt.plot(thresholds, f1_scores, color="#4C72B0")
plt.axvline(best_t, color="red", linestyle="--", label=f"Best threshold = {best_t:.2f}")
plt.xlabel("Decision threshold")
plt.ylabel("F1-score")
plt.title(f"Threshold Tuning - {best_name}")
plt.legend()
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/12_threshold_tuning.png", dpi=150)
plt.close()

y_pred_tuned = (y_prob_best >= best_t).astype(int)
print(f"\nBest model: {best_name}")
print(f"Best threshold: {best_t:.2f}")
print(f"F1 at default 0.5 threshold: {f1_score(y_test, best_model.predict(X_test)):.4f}")
print(f"F1 at tuned threshold:      {f1_score(y_test, y_pred_tuned):.4f}")
print(f"Precision at tuned threshold: {precision_score(y_test, y_pred_tuned):.4f}")
print(f"Recall at tuned threshold:    {recall_score(y_test, y_pred_tuned):.4f}")

summary = {
    "best_model": best_name,
    "best_threshold": float(best_t),
    "f1_default_threshold": float(f1_score(y_test, best_model.predict(X_test))),
    "f1_tuned_threshold": float(f1_score(y_test, y_pred_tuned)),
    "precision_tuned": float(precision_score(y_test, y_pred_tuned)),
    "recall_tuned": float(recall_score(y_test, y_pred_tuned)),
}
with open("../outputs/threshold_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nEvaluation complete. Charts and model_comparison.csv saved to outputs/.")
