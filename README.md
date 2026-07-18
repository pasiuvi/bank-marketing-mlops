# NIB 7072 - Question 1 - Bank Marketing Prediction
## How to run this on your own computer (VS Code, Windows) - step by step

You do not need to understand every line of code to run this. Just follow
these steps in order, exactly as written.

---

### STEP 1: Install Python (skip if you already have it)

1. Go to https://www.python.org/downloads/
2. Download the latest Python 3 version for Windows.
3. Run the installer. **Very important:** on the first screen, tick the box
   that says "Add Python to PATH" before clicking Install.
4. After it finishes, open the Start Menu, search "cmd", open Command Prompt,
   type `python --version` and press Enter. If it shows a version number
   (e.g. Python 3.12.1), it worked.

---

### STEP 2: Install VS Code (skip if you already have it)

1. Go to https://code.visualstudio.com/
2. Download and install it for Windows (just click Next through everything).
3. Open VS Code once installed.
4. Go to the Extensions icon on the left sidebar (looks like 4 squares) and
   install the extension called **"Python"** (published by Microsoft).

---

### STEP 3: Open this project folder in VS Code

1. Unzip the file you downloaded from Claude onto your Desktop (or anywhere
   you like). You should now have a folder called `project` with subfolders
   `code`, `data`, and `outputs` inside it.
2. Open VS Code.
3. Click **File → Open Folder...** and select the `project` folder.
4. You will now see the `code`, `data`, and `outputs` folders in the left
   sidebar of VS Code.

---

### STEP 4: Open a terminal inside VS Code

1. In VS Code, click **Terminal → New Terminal** from the top menu.
2. A black/dark panel will open at the bottom. This is where you will type
   commands.

---

### STEP 5: Create a virtual environment (keeps things clean and avoids conflicts)

Copy and paste each line below into the terminal, pressing Enter after each
one, and wait for it to finish before typing the next line.

```
python -m venv venv
venv\Scripts\activate
```

After the second command, you should see `(venv)` appear at the start of the
line in your terminal. That means it worked.

*(If you get an error saying scripts are disabled, open PowerShell as
Administrator and run: `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser`
then type `Y` and press Enter, then try `venv\Scripts\activate` again.)*

---

### STEP 6: Install the required libraries

With `(venv)` still showing in your terminal, run:

```
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn shap joblib
```

This will take a few minutes. Let it finish completely. (The `shap` library is
used by script 4 for explainability - it can take a little longer to
install than the others, that's normal.)

---

### STEP 7: Run the scripts, in this exact order

The `code` folder has 3 scripts, and they must be run in order because each
one uses the files created by the one before it.

In the VS Code terminal, first move into the code folder:

```
cd code
```

**Script 1 - cleans the data, explores it, and creates new features:**
```
python 01_eda_feature_engineering.py
```
This will take about 1-2 minutes. When it finishes, check the
`outputs/figures` folder - you should see 8 new chart images.

**Script 2 - trains and tunes the 5 machine learning models:**
```
python 02_model_development.py
```
This will take about 1-2 minutes. When it finishes, check the
`outputs/models` folder - you should see 5 `.pkl` files (these are your
saved, trained models).

**Script 3 - evaluates and compares all 5 models:**
```
python 03_model_evaluation.py
```
This will take under a minute. It will print a comparison table in the
terminal and save more charts to `outputs/figures`, plus a file called
`model_comparison.csv` in the `outputs` folder.

**Script 4 - detailed error analysis and SHAP explainability:**
```
python 04_error_analysis_and_shap.py
```
This will take 1-2 minutes (SHAP is a bit slower). It prints a breakdown of
correct/incorrect predictions and saves explainability charts to
`outputs/figures` (look for files starting with `14_`, `15_`, `16_`, `17_`).

---

### STEP 8: Check your results

- `outputs/figures/` - every chart used in the report (open any `.png` file
  by double-clicking it in the VS Code file list)
- `outputs/model_comparison.csv` - open this in Excel to see the metrics
  table for all 5 models
- `outputs/tuning_results.json` - the best hyperparameters found for each
  model
- `outputs/threshold_summary.json` - the threshold tuning result for the
  best model
- `outputs/models/` - the 5 trained model files, saved so you don't have to
  retrain them again

---

### If something goes wrong

- **"python is not recognized"** → Python was not added to PATH during
  install. Reinstall Python and make sure to tick "Add Python to PATH".
- **A library fails to install** → make sure `(venv)` is showing in your
  terminal before running the `pip install` command. If not, run
  `venv\Scripts\activate` again first.
- **"No such file or directory: ../data/..."** → make sure you ran `cd code`
  first, and that you are running the scripts from inside the `code` folder,
  not the main `project` folder.
- Each script can simply be re-run any time - they will overwrite their own
  output files safely.

---

### What each file in `code/` does

| File | Purpose | Coursework Task |
|---|---|---|
| `01_eda_feature_engineering.py` | Loads data, explores it, cleans it, creates 6 new features, does feature selection + PCA | Task 2 |
| `02_model_development.py` | Trains and tunes 5 models (Logistic Regression, KNN, Random Forest, XGBoost, Neural Network) | Task 3 |
| `03_model_evaluation.py` | Evaluates and compares all 5 models, does threshold tuning | Task 3 / Task 4 |
| `04_error_analysis_and_shap.py` | Detailed error analysis + SHAP explainability | Task 4 / Task 5 |
| `build_docx.js` | Generates the Word report (needs Node.js, not required to run the analysis) | — |

Note: the dataset (`bank-additional-full.csv`) is already included in the
`data` folder, so you do not need to download anything separately to run
this.

---

## PART 2: Running the prediction API (Task 6) - on your own computer first

The `code/05_api` folder contains a complete, working REST API that serves
the trained model. Try it on your own computer first before touching AWS -
if it works here, it will work in the cloud too.

### STEP A: Install the extra libraries needed for the API

With `(venv)` still active in your VS Code terminal:

```
cd ../05_api
pip install -r requirements.txt
```

*(if you closed VS Code since Part 1, reopen the project folder, open a new
terminal, run `venv\Scripts\activate`, then `cd code\05_api`)*

### STEP B: Start the API

```
uvicorn main:app --reload --port 8000
```

Leave this terminal window open and running - it is now acting as a small
web server on your own computer.

### STEP C: Test it

Open a web browser and go to:

```
http://127.0.0.1:8000/docs
```

This opens an interactive test page (built into FastAPI automatically).
Click on the green **POST /predict** box, click **"Try it out"**, and click
**"Execute"** using the example values already filled in. You will see a
prediction come back (a probability and a yes/no recommendation).

Alternatively, open a **second** VS Code terminal (keep the first one
running the server) and run:

```
venv\Scripts\activate
cd code\05_api
python test_api.py
```

This sends two example customers to your running API and prints the
predictions.

To stop the server when you're done, click back into its terminal and press
`Ctrl + C`.

---

## PART 3: Packaging with Docker (also Task 6)

This step wraps the API into a portable container. You will need
**Docker Desktop** installed first: download it from
https://www.docker.com/products/docker-desktop/ and install it (just click
through the installer, then restart your computer if it asks you to).
Open Docker Desktop once and leave it running in the background - the
commands below need it running.

In your VS Code terminal:

```
cd code\05_api
docker build -t bank-marketing-api .
docker run -p 8000:8000 bank-marketing-api
```

The first command builds the container image (takes a minute or two the
first time). The second command runs it - once it's running, test it
exactly the same way as Part 2, Step C, at `http://127.0.0.1:8000/docs`.

---

## PART 4: Deploying to AWS (since you already have an AWS account)

This uses **AWS App Runner**, which is the simplest way to get a container
running as a public web API on AWS, without needing to manually configure
servers, load balancers, or networking.

### STEP 1: Install the AWS CLI

1. Download it from https://aws.amazon.com/cli/ and install it for Windows.
2. Open a new terminal and run `aws --version` to confirm it installed.
3. Run `aws configure` and enter your AWS Access Key ID, Secret Access Key,
   and preferred region (e.g. `us-east-1`) when prompted. You can create an
   access key from the AWS Console under **IAM → Users → your user →
   Security credentials → Create access key**, if you don't have one yet.

### STEP 2: Create a container registry (ECR) and push your image

Replace `123456789012` below with your actual AWS Account ID (visible in
the top-right of the AWS Console), and `us-east-1` with your chosen region.

```
aws ecr create-repository --repository-name bank-marketing-api --region us-east-1

aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 123456789012.dkr.ecr.us-east-1.amazonaws.com

docker tag bank-marketing-api:latest 123456789012.dkr.ecr.us-east-1.amazonaws.com/bank-marketing-api:latest

docker push 123456789012.dkr.ecr.us-east-1.amazonaws.com/bank-marketing-api:latest
```

### STEP 3: Deploy it with App Runner (using the AWS Console - easiest for a first attempt)

1. Log into the AWS Console and search for **"App Runner"**.
2. Click **Create service**.
3. Choose **Container registry** → **Amazon ECR** → select the
   `bank-marketing-api` repository and the `latest` image tag you just
   pushed.
4. Under **Deployment settings**, choose **Automatic** (so App Runner
   redeploys automatically whenever you push a new image later).
5. Set **Port** to `8000` (this matches the `EXPOSE 8000` in the Dockerfile).
6. Choose a small instance size to start (1 vCPU / 2 GB is plenty for this
   model) to keep costs low.
7. Click **Create & deploy**. This takes a few minutes.
8. Once it shows **Running**, App Runner gives you a public URL like
   `https://xxxxx.us-east-1.awsapprunner.com`. Visit
   `https://xxxxx.us-east-1.awsapprunner.com/docs` in your browser - this is
   now your live prediction API, running in the cloud.

**A note on cost:** App Runner charges for the compute time your container
actually uses. For testing and coursework purposes, remember to go to the
App Runner console and **pause or delete the service** when you are done
testing, so you don't get charged for it sitting idle.

### STEP 4 (optional, more advanced): S3 for data/model storage

To follow the full architecture described in the Task 6 write-up, you can
also upload your `data/` and `outputs/models/` folders to an S3 bucket:

```
aws s3 mb s3://your-unique-bucket-name-here
aws s3 cp ../../data/bank-additional-full.csv s3://your-unique-bucket-name-here/data/
aws s3 cp ../../outputs/models/ s3://your-unique-bucket-name-here/models/ --recursive
```

This isn't required for the API to work (the model files are already baked
into the Docker image), but it matches the "model storage" and "data
versioning" parts of the Task 6 architecture, and is worth doing if you
want to show it working in a screenshot for your submission.
