# COMPLETE GUIDE: Run Everything + Deploy to AWS
### Follow this top to bottom, in order. Every command is exact - copy/paste them.

This covers: setting up the new MLOps files, running the full pipeline,
Git version control (with real commits, pushed to GitHub), MLflow,
automated testing, CI/CD, monitoring, and full AWS deployment.

---

## PART 0: Get the new files into place

You already have a `project` folder from before. The new zip contains an
**updated version** of that same folder (same structure, plus new MLOps
files added). Easiest approach: replace your old folder entirely.

1. Close VS Code if it's open.
2. Rename your old folder (don't delete it yet, just in case):
   right-click `project` on your Desktop/Documents → Rename → call it
   `project_OLD`.
3. Unzip the new `NIB7072_Q1_Code_and_Data.zip` in the same location.
   You should now have a fresh `project` folder containing `code`, `data`,
   `outputs`, plus new files: `requirements.txt`, `MLOPS_GUIDE.md`, and a
   hidden `.git` folder (you won't see it in File Explorer unless hidden
   items are shown - that's normal, it's already there).
4. Open VS Code → File → Open Folder... → select the new `project` folder.
5. Open a terminal (Terminal → New Terminal).

---

## PART 1: Set up Python again in the new folder

```
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

This single `requirements.txt` now installs everything you need: the
original ML libraries, the API libraries, AND the new MLOps tools
(MLflow, pytest, httpx, scipy) all in one go. This will take a few
minutes - let it finish completely.

**Reminder from before:** always use `python -m pip install`, never plain
`pip install`, on your machine. And remember: every time you open a *new*
terminal tab, you must run `venv\Scripts\activate` again before anything
else.

---

## PART 2: Run the core ML pipeline (Tasks 2-5)

```
cd code
python 01_eda_feature_engineering.py
python 02_model_development.py
python 03_model_evaluation.py
python 04_error_analysis_and_shap.py
```

Same as before - this regenerates all your charts, trained models, and
result files fresh in this new folder. Takes a few minutes total.

---

## PART 3: Git Version Control

Your new folder already has Git set up with 2 real commits in its history
(you can check with `git log` once inside the `project` folder - not
`code`). Now let's push this to GitHub so you have a real, public (or
private) repository to show at your viva.

### 3.1 Create a GitHub account (skip if you have one)

Go to https://github.com and sign up.

### 3.2 Create a new empty repository

1. Click the **+** icon top-right → **New repository**
2. Name it something like `bank-marketing-mlops`
3. **Important:** do NOT tick "Add a README" or any other initialization
   option - leave it completely empty, since you already have files ready
   to push.
4. Click **Create repository**
5. Copy the URL it shows you, something like:
   `https://github.com/yourusername/bank-marketing-mlops.git`

### 3.3 Connect and push (run from the `project` folder, not `code`)

```
cd ..
git remote add origin https://github.com/yourusername/bank-marketing-mlops.git
git branch -M main
git push -u origin main
```

It may ask you to log into GitHub in a browser popup the first time -
just follow the prompts.

### 3.4 Confirm it worked

Refresh your GitHub repository page in the browser. You should see all
your files, and clicking on "commits" (near the top) should show your
real commit history - this is your proof of genuine version control.

### 3.5 Make one more commit yourself (good for your viva - shows YOU used it, not just that it came pre-made)

After running Part 2's scripts, some output files changed. Commit that:

```
git add .
git commit -m "Re-ran pipeline and regenerated results"
git push
```

---

## PART 4: MLflow Experiment Tracking

```
cd code
python retrain_pipeline.py
```

This trains a fresh model and logs the full experiment. Then, to view the
dashboard:

```
mlflow ui --backend-store-uri sqlite:///../mlflow.db
```

Leave that running, open your browser to **http://127.0.0.1:5000**, and
you'll see your training run(s) with full metrics - a great screenshot
for your viva. Press `Ctrl+C` in that terminal when you're done viewing it.

---

## PART 5: Automated Testing

```
cd code
python -m pytest tests/ -v
```

You should see 14 tests, all passing. This is your automated test suite -
proof the model AND the API both work correctly, checked automatically
rather than just claimed.

---

## PART 6: Monitoring and Drift Detection

First generate some real prediction traffic to analyse (the API tests
from Part 5 already logged a few, but let's add more):

```
python -m pytest tests/test_api.py -v
```

Then check for drift:

```
python monitoring/check_drift.py
```

This compares that traffic against your training data statistics - real
output, not a mockup.

---

## PART 7: CI/CD (GitHub Actions) - activates automatically once pushed

Since you already pushed to GitHub in Part 3, go to your repository page
in the browser → click the **"Actions"** tab. You should see a workflow
run automatically triggered by your push, showing each step (install,
download data, train, test, build) with a green checkmark when it
succeeds. This is what a real, live CI/CD pipeline looks like - screenshot
this for your viva.

If you make another commit and push (like in step 3.5), you'll see a new
run appear automatically each time.

---

## PART 8: Run the API locally

```
cd 05_api
python -m pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Test at `http://127.0.0.1:8000/docs`, same as always.

---

## PART 9: Deploy to AWS (this is what your lecturer needs to see)

### 9.1 Build the Docker image

Open a new terminal (keep the API one running if you like), activate the
venv again, navigate to the API folder:

```
venv\Scripts\activate
cd code\05_api
```

Make sure Docker Desktop is open and running (whale icon in taskbar),
then:

```
docker build -t bank-marketing-api .
```

### 9.2 Clean up any old containers with the same name first

```
docker rm -f bank-api
```

(this will say "Error: No such container" if there wasn't one - that's
fine, ignore it)

### 9.3 Test it locally in Docker first

```
docker run -d -p 8000:8000 --name bank-api bank-marketing-api
```

Test at `http://127.0.0.1:8000/docs`. Once confirmed working:

```
docker stop bank-api
docker rm bank-api
```

### 9.4 Push to AWS ECR

You already set this up before, so your credentials should still work.
If it's been a while, reconnect first:

```
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 472702494721.dkr.ecr.us-east-1.amazonaws.com
```

Should say "Login Succeeded." Then:

```
docker tag bank-marketing-api:latest 472702494721.dkr.ecr.us-east-1.amazonaws.com/bank-marketing-api:latest
docker push 472702494721.dkr.ecr.us-east-1.amazonaws.com/bank-marketing-api:latest
```

*(Note: `aws ecr create-repository` is NOT needed again - you already
created it. If you somehow get a "does not exist" error, run:*
```
aws ecr create-repository --repository-name bank-marketing-api --region us-east-1
```
*first, then repeat the login/tag/push above.)*

### 9.5 Deploy with ECS Express Mode

1. AWS Console → search **"ECS"** → left sidebar → **Express Mode**
2. Click **Create**
3. **Browse ECR images** → select `bank-marketing-api` → tag `latest` →
   **Select image**
4. Expand **Additional configurations - optional**
5. Set **Container port** = `8000`
6. Set **Health check path** = `/health`
7. Leave everything else on default → click **Create**
8. Wait a few minutes until it shows **Active** and **1 running**

### 9.6 Test the live deployment

Copy the **Application URL** shown on the service page, and visit
`<that url>/docs` in your browser. Test it the same way as always
(POST /predict → Try it out → Execute). **Take a screenshot of this** -
it's your proof of a genuinely live AWS deployment for your lecturer.

### 9.7 IMPORTANT: retrain-and-redeploy demonstration for your viva

If your lecturer hands you a new dataset live at the viva, here's the
full sequence to run in front of them:

```
cd code
python retrain_pipeline.py --data "C:\path\to\their\new_dataset.csv"
cd 05_api
docker rm -f bank-api
docker build -t bank-marketing-api .
docker run -d -p 8000:8000 --name bank-api bank-marketing-api
```

Test locally first (`http://127.0.0.1:8000/docs`) to confirm the new
model works, then repeat steps 9.4-9.6 above to push the updated model
live to AWS if you want to show the redeployment too.

### 9.8 Clean up AWS when finished (avoid ongoing charges)

Go back to the ECS Express Mode service page → click **Delete service**.

---

## Quick reference: the whole thing, start to finish, condensed

```
cd project
venv\Scripts\activate
cd code
python 01_eda_feature_engineering.py
python 02_model_development.py
python 03_model_evaluation.py
python 04_error_analysis_and_shap.py
python retrain_pipeline.py
python -m pytest tests/ -v
python monitoring/check_drift.py
cd ..
git add .
git commit -m "Full pipeline run"
git push
cd code\05_api
docker rm -f bank-api
docker build -t bank-marketing-api .
docker run -d -p 8000:8000 --name bank-api bank-marketing-api
```

Then AWS push + ECS Express Mode deploy as in Part 9.4-9.6.

---

## If anything goes wrong

Refer back to `HOW_TO_RUN_Guide.md` (Troubleshooting table, Part 8) for
fixes to the errors you hit before (venv not activating, wrong folder,
Docker not running, port conflicts, AWS login issues) - all of those same
fixes still apply here, since the setup is the same, just with more
pieces added on top.
