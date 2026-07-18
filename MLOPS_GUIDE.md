# Industry-Level MLOps Guide - Question 1

This document explains everything added on top of your original Question 1
submission to make the MLOps side genuinely real rather than just designed
on paper, and maps each piece directly to the coursework's requirements.

---

## What changed, and why

Your original Task 6 write-up correctly *described* an MLOps strategy, but
several pieces (Git version control, experiment tracking, automated
testing, CI/CD) were only described, not actually built. This guide adds
the real, working versions of each one. Nothing about your existing
results changed - this sits on top of what you already had.

---

## 1. Git Version Control

**What it is:** a system that tracks every change to your code over time,
so you can see history, undo mistakes, and collaborate safely.

**What was set up:** a Git repository was initialised inside your `project`
folder, with a `.gitignore` file that deliberately excludes large files
that don't belong in source control (the dataset CSV, trained model `.pkl`
files, log files) - this is standard practice, since Git is for *code*,
not large binary data.

### To use this yourself in VS Code:

```
cd "C:\Users\User\Documents\Question 1 Applied Supervised Machine Learning\project"
git init
git add .
git commit -m "Initial commit: full ML pipeline, API, and coursework deliverables"
```

### To push it to GitHub (so you have a real, linkable repository for your viva):

1. Go to https://github.com and create a new **empty** repository (don't
   tick "Add a README" - you already have files to push).
2. Copy the URL it gives you, something like
   `https://github.com/yourusername/bank-marketing-mlops.git`
3. Back in your terminal:
```
git remote add origin https://github.com/yourusername/bank-marketing-mlops.git
git branch -M main
git push -u origin main
```

Now you have a real, public (or private) Git history you can show at your
viva, with actual commits, not just a claim that you used version control.

---

## 2. Experiment Tracking + Model Versioning (MLflow)

**What it is:** a tool that automatically logs every training run - what
hyperparameters were used, what metrics resulted, and a copy of the model
itself - so you can compare runs and know exactly which model came from
which settings and which data.

**File:** `code/retrain_pipeline.py`

Every time this script runs, it logs to MLflow:
- Which dataset file was used (and when it was last modified - acts as a
  simple data version tag)
- The model's hyperparameters
- Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC on the test set
- The trained model itself, as a versioned artifact

### To run it:
```
cd code
python retrain_pipeline.py
```

### To view the experiment tracking dashboard:
```
cd code
mlflow ui --backend-store-uri sqlite:///../mlflow.db
```
Then open **http://127.0.0.1:5000** in your browser. You'll see every
training run ever done, with full metric history, filterable and
sortable - this is the screenshot to show at your viva to prove real
experiment tracking, not just a claim in a document.

---

## 3. Data Versioning and Model Versioning

Handled two ways, both real:

- **Data versioning:** `retrain_pipeline.py` tags every MLflow run with a
  fingerprint of exactly which data file was used (filename + modification
  time), so you can always trace a model back to the exact data that
  produced it.
- **Model versioning:** every training run's model is stored as a distinct
  MLflow artifact (never overwritten), AND the "production" model files
  used by the live API are only replaced if the new model passes an
  automated quality check (see Section 4) - this is the promotion gate a
  real MLOps system uses.

---

## 4. THE KEY PIECE FOR YOUR VIVA: Retraining on a New Dataset

This is the direct answer to your lecturer's question: **"if I give you
another dataset, can your API do this too?"**

**File:** `code/retrain_pipeline.py`

### If your lecturer hands you a new dataset with the SAME columns as the
### bank marketing data (age, job, marital, education, ... , y):

```
cd code
python retrain_pipeline.py --data "C:\path\to\the\new\dataset.csv"
```

This single command will:
1. Load and validate the new file has the right columns (fails with a
   clear error message immediately if not, rather than crashing
   confusingly later)
2. Clean it (duplicates, unknown values, outliers) - identical logic to
   your original Task 2 work, reused rather than duplicated
3. Engineer the same 6 features
4. Retrain a Random Forest on it
5. Log the whole experiment to MLflow
6. **Automatically test** whether the new model is at least as good as
   whatever is currently deployed (an automated quality gate)
7. Only if it passes, replace the production model files, including the
   copies your API actually loads

### Then to actually redeploy the new model:
```
cd code\05_api
docker build -t bank-marketing-api .
docker run -d -p 8000:8000 --name bank-api bank-marketing-api
```
(and push to AWS ECR / update your ECS service, same as before, if you
want it live in the cloud again)

### If the new dataset has DIFFERENT columns entirely:

Be honest about this if asked: this pipeline is built for datasets sharing
the bank marketing schema. A genuinely different dataset (different
columns, different problem) would need the feature engineering logic in
`code/ml_pipeline_utils.py` adjusted for the new column names - the
*architecture* (clean → engineer features → select features → train →
track → test → promote) is fully reusable, but the specific feature
engineering steps are naturally tied to what the data actually contains.
This is true of any real MLOps pipeline, not a limitation specific to your
work - being able to explain this distinction clearly is itself a strong
answer to give at a viva.

---

## 5. Continuous Integration and Continuous Deployment (CI/CD)

**File:** `.github/workflows/ci.yml`

This is a GitHub Actions workflow: a set of instructions that automatically
run on GitHub's own servers every time you push code. It:

1. Checks out your code
2. Installs all dependencies
3. Downloads the dataset
4. Runs `retrain_pipeline.py` (proves the whole pipeline still works)
5. Runs your full automated test suite (`pytest`)
6. If everything passes, builds the Docker image
7. Uploads the trained model as a downloadable build artifact

**This only activates once your code is pushed to GitHub** (Section 1). Once
pushed, go to your repository's **Actions** tab on github.com and you'll
see it running automatically, with a full log of every step, and a green
checkmark or red X depending on whether it passed - this is what a real
CI/CD pipeline looks like, and it's a strong thing to show live at a viva.

---

## 6. Automated Testing

**Files:** `code/tests/test_model.py` and `code/tests/test_api.py`

A full `pytest` suite (14 tests) that automatically checks:
- The model file exists and loads without error
- Predictions are valid probabilities (not NaN, not out of range)
- The production model meets a minimum quality bar (F1 ≥ 0.50)
- The model's predictions make basic business sense (a promising customer
  scores higher than an unpromising one)
- The API's `/health` and `/predict` endpoints respond correctly
- The API correctly rejects malformed requests (422 error)
- The API doesn't crash on a category it's never seen before

### To run all tests:
```
cd code
python -m pytest tests/ -v
```

**Honest note worth knowing:** while building these tests, one genuinely
found and fixed a real bug - the API was missing the `month` field when
building a customer's feature row, which would have broken if a retrained
model ever selected `month` as an important feature (which one retrain run
actually did). This is a great, true story to tell at a viva: automated
testing isn't just a checkbox, it caught something real.

---

## 7. Monitoring, Data Drift Detection, and Retraining

**Files:** `code/05_api/main.py` (logging), `code/monitoring/check_drift.py`
(analysis)

Every prediction the live API makes is now automatically logged to
`code/monitoring/logs/prediction_log.csv` (customer details + the
predicted probability + a timestamp).

### To check for drift:
```
cd code
python monitoring/check_drift.py
```

This compares the customers the API has actually been asked about recently
against the original training data's statistics, using a Kolmogorov-Smirnov
statistical test on key numeric features (age, duration, campaign,
euribor3m), and flags anything that's moved suspiciously far - a real,
working implementation of the "data drift detection" the coursework brief
asks for, not just a described concept.

**To generate some log data to test this yourself:** just send a few
requests to the API (through `/docs` in your browser, or by running
`python -m pytest code/tests/test_api.py`), then run the drift check again.

---

## 8. What's Genuinely Automated vs. What's Described (be honest about this)

| Component | Status |
|---|---|
| Git version control | ✅ Real - actual commits, actual history |
| MLflow experiment tracking | ✅ Real - actual logged runs, queryable dashboard |
| Retraining on new data | ✅ Real - tested with the original dataset, schema-validated |
| Automated model quality gate | ✅ Real - tested that it correctly blocks a worse model |
| Automated pytest suite | ✅ Real - 14 passing tests, found a real bug |
| CI/CD pipeline definition | ✅ Real, valid YAML - **activates once pushed to GitHub** |
| Prediction logging | ✅ Real - genuinely writes to a CSV on every request |
| Drift detection | ✅ Real - genuine statistical test on genuine logged data |
| Full auto-deploy to AWS on every push | ⚠️ Described, not wired up - would need AWS credentials stored as GitHub Secrets, intentionally left as a manual step for this submission (explained directly in the CI/CD file's comments) |

Being able to draw this line clearly - what's actually running versus what
would need one more step to fully automate - is a stronger viva answer
than claiming everything is 100% automated when a small, clearly-labelled
piece isn't.
