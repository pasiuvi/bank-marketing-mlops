"""
Question 1 - Task 2: Data Analysis and Feature Engineering
Bank Marketing Dataset (UCI)

This script:
 - loads the raw data
 - explores it (shape, types, missing values, target balance)
 - visualizes distributions and correlations
 - cleans it (handles "unknown" values, duplicates, outliers)
 - engineers 4+ new features
 - applies feature selection (feature importance) and PCA
 - saves a cleaned, model-ready dataset for the next script
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA

sns.set_style("whitegrid")
FIG_DIR = "../outputs/figures"
import os
os.makedirs(FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------
df = pd.read_csv("../data/bank-additional-full.csv", sep=";")
print("Shape:", df.shape)
print(df.head())
print(df.dtypes)

# ---------------------------------------------------------------
# 2. BASIC EXPLORATION
# ---------------------------------------------------------------
print("\nTarget distribution:")
print(df["y"].value_counts())
print(df["y"].value_counts(normalize=True) * 100)

# target imbalance plot
plt.figure(figsize=(5, 4))
sns.countplot(x="y", data=df, palette=["#4C72B0", "#DD8452"])
plt.title("Target Class Distribution (Term Deposit Subscription)")
plt.xlabel("Subscribed to term deposit")
plt.ylabel("Number of customers")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/01_target_balance.png", dpi=150)
plt.close()

# "unknown" values act as missing data in this dataset
unknown_counts = (df == "unknown").sum()
unknown_counts = unknown_counts[unknown_counts > 0].sort_values(ascending=False)
print("\n'unknown' values per column (these behave like missing data):")
print(unknown_counts)

plt.figure(figsize=(7, 4))
unknown_counts.plot(kind="barh", color="#C44E52")
plt.title("Count of 'unknown' (missing) values per column")
plt.xlabel("Number of records")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/02_missing_unknown_values.png", dpi=150)
plt.close()

# duplicates
n_dupes = df.duplicated().sum()
print(f"\nDuplicate rows found: {n_dupes}")

# numeric distributions
num_cols = ["age", "duration", "campaign", "pdays", "previous",
            "emp.var.rate", "cons.price.idx", "cons.conf.idx",
            "euribor3m", "nr.employed"]

fig, axes = plt.subplots(3, 4, figsize=(18, 12))
axes = axes.flatten()
for i, col in enumerate(num_cols):
    sns.histplot(df[col], kde=True, ax=axes[i], color="#4C72B0")
    axes[i].set_title(col)
for j in range(len(num_cols), len(axes)):
    fig.delaxes(axes[j])
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/03_numeric_distributions.png", dpi=150)
plt.close()

# outlier check via boxplots
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
axes = axes.flatten()
outlier_cols = ["age", "duration", "campaign", "pdays", "previous", "cons.conf.idx"]
for i, col in enumerate(outlier_cols):
    sns.boxplot(x=df[col], ax=axes[i], color="#55A868")
    axes[i].set_title(col)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/04_outlier_boxplots.png", dpi=150)
plt.close()

# correlation heatmap (numeric only)
plt.figure(figsize=(10, 8))
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap - Numeric Features")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/05_correlation_heatmap.png", dpi=150)
plt.close()

# categorical vs target (a few key ones)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
cat_plot_cols = ["job", "education", "marital", "poutcome"]
for i, col in enumerate(cat_plot_cols):
    ax = axes.flatten()[i]
    rate = df.groupby(col)["y"].apply(lambda x: (x == "yes").mean() * 100).sort_values()
    rate.plot(kind="barh", ax=ax, color="#8172B2")
    ax.set_title(f"Subscription rate (%) by {col}")
    ax.set_xlabel("% subscribed")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/06_categorical_subscription_rate.png", dpi=150)
plt.close()

print("\nAll EDA charts saved to outputs/figures/")

# ---------------------------------------------------------------
# 3. DATA CLEANING
# ---------------------------------------------------------------
df_clean = df.copy()

# 3a. remove duplicate rows
df_clean = df_clean.drop_duplicates()
print(f"\nRows after removing duplicates: {df_clean.shape[0]}")

# 3b. treat "unknown" as missing, then impute with the most frequent value
#     per column (safe, simple approach for categorical missing data)
cat_cols_with_unknown = unknown_counts.index.tolist()
for col in cat_cols_with_unknown:
    df_clean[col] = df_clean[col].replace("unknown", np.nan)
    mode_val = df_clean[col].mode()[0]
    df_clean[col] = df_clean[col].fillna(mode_val)

print("Remaining 'unknown' values:", (df_clean == "unknown").sum().sum())

# 3c. handle the special pdays code (999 = "never contacted before")
#     999 is not a real numeric distance, it's a flag - keep it, but we will
#     also create a cleaner flag feature for it in the feature engineering step

# 3d. cap extreme outliers in 'campaign' and 'duration' using the IQR rule
#     (values beyond this are realistic but extreme - capping avoids models
#     being distorted by a handful of very long calls / very high contact counts)
for col in ["campaign", "duration"]:
    q1, q3 = df_clean[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    upper = q3 + 3 * iqr
    n_capped = (df_clean[col] > upper).sum()
    df_clean[col] = np.where(df_clean[col] > upper, upper, df_clean[col])
    print(f"Capped {n_capped} extreme outliers in '{col}' at {upper:.1f}")

# ---------------------------------------------------------------
# 4. FEATURE ENGINEERING (4+ new features)
# ---------------------------------------------------------------

# Feature 1: was the customer ever contacted before this campaign? (flag from pdays)
df_clean["was_contacted_before"] = (df_clean["pdays"] != 999).astype(int)

# Feature 2: age group (banded age is often more predictive than raw age
# for marketing response, and it's an easy business-friendly feature)
df_clean["age_group"] = pd.cut(
    df_clean["age"],
    bins=[0, 25, 35, 45, 55, 65, 100],
    labels=["<=25", "26-35", "36-45", "46-55", "56-65", "65+"]
)

# Feature 3: total number of contacts across this and previous campaigns
df_clean["total_contacts"] = df_clean["campaign"] + df_clean["previous"]

# Feature 4: call duration per contact attempt (efficiency of the call)
df_clean["duration_per_contact"] = df_clean["duration"] / df_clean["campaign"].replace(0, 1)

# Feature 5: economic pressure index - a simple combined score from the
# 3 macro-economic indicators (rough proxy for "how favourable is the economy
# for saving money right now")
scaler_econ = StandardScaler()
econ_scaled = scaler_econ.fit_transform(df_clean[["emp.var.rate", "cons.conf.idx", "euribor3m"]])
df_clean["economic_pressure_index"] = econ_scaled.mean(axis=1)

# Feature 6: is this client "high potential" based on previous campaign success
df_clean["previous_success"] = (df_clean["poutcome"] == "success").astype(int)

print("\nNew engineered features added:")
print(["was_contacted_before", "age_group", "total_contacts",
       "duration_per_contact", "economic_pressure_index", "previous_success"])

# ---------------------------------------------------------------
# 5. ENCODING FOR MODELING
# ---------------------------------------------------------------
df_model = df_clean.copy()
df_model["y"] = (df_model["y"] == "yes").astype(int)

cat_cols = df_model.select_dtypes(include=["object", "category"]).columns.tolist()
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col].astype(str))
    le_dict[col] = le

# ---------------------------------------------------------------
# 6. FEATURE SELECTION - Random Forest importance
# ---------------------------------------------------------------
X = df_model.drop(columns=["y"])
y = df_model["y"]

rf_selector = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
rf_selector.fit(X, y)

importances = pd.Series(rf_selector.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 15 features by Random Forest importance:")
print(importances.head(15))

plt.figure(figsize=(8, 8))
importances.head(15).sort_values().plot(kind="barh", color="#4C72B0")
plt.title("Top 15 Feature Importances (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/07_feature_importance.png", dpi=150)
plt.close()

# keep the top 18 features (drop the weakest, noisiest ones)
top_features = importances.head(18).index.tolist()
X_selected = X[top_features]

# ---------------------------------------------------------------
# 7. PCA (dimensionality reduction check - reported for discussion,
#    the tree/boosting models will use the selected features directly
#    since PCA components are harder to explain to a business audience,
#    but PCA is included here to satisfy and demonstrate the requirement)
# ---------------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_selected)

pca = PCA(n_components=0.90, random_state=42)  # keep 90% variance
X_pca = pca.fit_transform(X_scaled)
print(f"\nPCA: {pca.n_components_} components explain 90% of variance "
      f"(out of {X_selected.shape[1]} original features)")

plt.figure(figsize=(7, 5))
plt.plot(np.cumsum(pca.explained_variance_ratio_), marker="o", color="#DD8452")
plt.axhline(0.9, color="red", linestyle="--", label="90% variance threshold")
plt.xlabel("Number of components")
plt.ylabel("Cumulative explained variance")
plt.title("PCA - Cumulative Explained Variance")
plt.legend()
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/08_pca_variance.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 8. SAVE CLEANED / MODEL-READY DATA
# ---------------------------------------------------------------
X_selected.to_csv("../data/X_features.csv", index=False)
y.to_csv("../data/y_target.csv", index=False)
df_clean.to_csv("../data/bank_cleaned_readable.csv", index=False)

# save the encoders + econ scaler + selected feature list so the deployment
# API (05_api) can turn raw, human-readable inputs into the exact same
# model-ready format used here, without duplicating this logic
import joblib
import os as _os
_os.makedirs("../outputs/models", exist_ok=True)
joblib.dump({
    "label_encoders": le_dict,
    "econ_scaler": scaler_econ,
    "top_features": top_features,
    "age_bins": [0, 25, 35, 45, 55, 65, 100],
    "age_labels": ["<=25", "26-35", "36-45", "46-55", "56-65", "65+"],
}, "../outputs/models/feature_pipeline.pkl")

print("\nSaved: X_features.csv, y_target.csv, bank_cleaned_readable.csv, feature_pipeline.pkl")
print("Task 2 script finished successfully.")
