# NIB 7072 - Question 1 - Complete How-To Guide
### For a first-time data science / VS Code / AWS user

This guide assumes you have never used VS Code, Python, Docker, or AWS
before. Follow it top to bottom, in order. Don't skip steps even if they
look obvious - each one sets up something the next one needs.

---

## TABLE OF CONTENTS

1. Install the tools you need (one-time setup)
2. Open the project in VS Code
3. Run the 4 analysis scripts (Tasks 2, 3, 4, 5)
4. Run the prediction API on your own computer (Task 6)
5. Package the API with Docker (Task 6)
6. Deploy the API to AWS (Task 6)
7. What to screenshot for your submission
8. Troubleshooting - common errors and fixes

---

## PART 1: Install the tools you need (one-time setup)

You only need to do this section once. If you already installed these
tools before, skip to Part 2.

### 1.1 Install Python

1. Go to **https://www.python.org/downloads/**
2. Click the big yellow "Download Python" button.
3. Open the downloaded installer.
4. **Important:** on the very first screen, tick the checkbox at the bottom
   that says **"Add Python to PATH"**. If you miss this, nothing else will
   work correctly.
5. Click "Install Now" and wait for it to finish.
6. To check it worked: open the Start Menu, type `cmd`, press Enter. In the
   black window that opens, type `python --version` and press Enter. You
   should see something like `Python 3.12.1`.

### 1.2 Install VS Code

1. Go to **https://code.visualstudio.com/**
2. Download and install it (click Next through all the default options).
3. Open VS Code once installed.
4. Click the Extensions icon on the far-left sidebar (it looks like 4 small
   squares, one detached).
5. Search for **"Python"** and install the one made by Microsoft.

### 1.3 Install Docker Desktop (needed later, for Part 5)

1. Go to **https://www.docker.com/products/docker-desktop/**
2. Download and install Docker Desktop for Windows.
3. It may ask you to restart your computer - do so if asked.
4. After restarting, open Docker Desktop once and leave it running in the
   background (you'll see a small whale icon in your taskbar when it's
   ready). It needs to stay running any time you use Docker commands.

### 1.4 Install the AWS CLI (needed later, for Part 6)

1. Go to **https://aws.amazon.com/cli/**
2. Download and install the Windows version.
3. Open a new Command Prompt and type `aws --version` to confirm it
   installed.

---

## PART 2: Open the project in VS Code

1. Find the zip file you downloaded from Claude (`NIB7072_Q1_Code_and_Data.zip`).
2. Right-click it → **Extract All...** → choose your Desktop (or anywhere
   you like) → Extract.
3. You now have a folder called `project`, with these subfolders inside:
   - `code` - all the Python scripts
   - `data` - the dataset (already included, you don't need to download it)
   - `outputs` - charts, trained models, and results (already generated)
4. Open VS Code.
5. Click **File → Open Folder...** and select the `project` folder.
6. Click **Terminal → New Terminal** from the top menu. A dark panel opens
   at the bottom - this is where you'll type every command in this guide.

### 2.1 Set up a clean Python environment

Copy-paste each line below into the terminal, one at a time, pressing
Enter after each and waiting for it to finish:

```
python -m venv venv
venv\Scripts\activate
```

After the second line, you should see `(venv)` appear at the start of your
terminal line. That confirms it worked.

*If you get a red error about "execution policies" or "scripts disabled":*
open the Start Menu, search "PowerShell", right-click it, choose
**"Run as Administrator"**, then type:
```
Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
```
Type `Y` and press Enter, close that window, and try
`venv\Scripts\activate` again in your normal VS Code terminal.

### 2.2 Install the required libraries

With `(venv)` showing in your terminal, run:

```
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn shap joblib
```

This takes a few minutes - just wait for it to finish completely before
moving on.

---

## PART 3: Run the 4 analysis scripts, in order

These scripts must be run in this exact order, because each one uses files
created by the one before it. In your terminal:

```
cd code
```

### Script 1 - cleans the data and builds new features (Task 2)

```
python 01_eda_feature_engineering.py
```

Takes about 1-2 minutes. When done, check the `outputs/figures` folder -
you should see new chart images appear there.

### Script 2 - trains and tunes the 5 machine learning models (Task 3)

```
python 02_model_development.py
```

Takes about 1-2 minutes. When done, check `outputs/models` - you should
see 5 files ending in `.pkl` (these are your trained models, saved so you
never have to retrain them again).

### Script 3 - compares all 5 models (Task 3 / Task 4)

```
python 03_model_evaluation.py
```

Takes under a minute. Prints a results table directly in the terminal and
saves more charts to `outputs/figures`.

### Script 4 - error analysis and explainability (Task 4 / Task 5)

```
python 04_error_analysis_and_shap.py
```

Takes 1-2 minutes (this one is a little slower because of the SHAP
explainability step). Prints a breakdown of correct/incorrect predictions
and saves more charts.

**After all 4 scripts finish**, your `outputs` folder contains everything
referenced in the Word report: every chart, every metric, and every trained
model file, all generated from your own run.

---

## PART 4: Run the prediction API on your own computer (Task 6)

This turns your trained model into a live web service you can send
requests to - the first step toward a real deployment.

### 4.1 Install the extra libraries for the API

```
cd ../code/05_api
pip install -r requirements.txt
```

*(if you're starting a fresh terminal session, remember to run
`venv\Scripts\activate` again first, from the `project` folder)*

### 4.2 Start the API

```
uvicorn main:app --reload --port 8000
```

Leave this terminal open and running - it's now acting as a small web
server on your computer. You'll see log messages appear here as it
receives requests.

### 4.3 Test it in your browser

Open any web browser and go to:

```
http://127.0.0.1:8000/docs
```

This is an automatic, interactive test page. Click the green
**POST /predict** box, click **"Try it out"**, then click **"Execute"**
using the example values already filled in. Scroll down slightly - you'll
see a response with a subscription probability and a recommendation.

### 4.4 (Optional) Test it with the included Python script

Open a **second** VS Code terminal (Terminal → New Terminal - keep the
first one running the server) and run:

```
venv\Scripts\activate
cd code\05_api
python test_api.py
```

This sends two example customers through your live API and prints the
results - a good thing to include a screenshot of for your submission.

To stop the server when finished, click into its terminal and press
`Ctrl + C`.

---

## PART 5: Package the API with Docker (Task 6)

Make sure Docker Desktop (installed in Part 1.3) is open and running first
(check for the whale icon in your taskbar).

In your VS Code terminal:

```
cd code\05_api
docker build -t bank-marketing-api .
```

This builds your container - the first time takes a minute or two. Then
run it:

```
docker run -p 8000:8000 bank-marketing-api
```

Test it exactly the same way as Part 4.3, by visiting
`http://127.0.0.1:8000/docs` in your browser. If it responds the same way
as before, your model is now successfully containerized - this is a genuine
"it works the same everywhere" package, ready for the cloud.

Press `Ctrl + C` in that terminal to stop it when you're done.

---

## PART 6: Deploy to AWS (Task 6)

This is the real cloud deployment step, using **AWS App Runner** - the
simplest way on AWS to turn a container into a public, secure web API
without manually configuring servers.

### 6.1 Connect the AWS CLI to your account

In your terminal:

```
aws configure
```

It will ask you for 4 things, one at a time:
- **AWS Access Key ID** and **AWS Secret Access Key** - if you don't have
  these yet, log into the AWS Console in your browser → click your account
  name (top right) → **Security credentials** → scroll to **Access keys**
  → **Create access key** → choose "Command Line Interface (CLI)" → copy
  both values it shows you (you only get to see the secret key once, so
  copy it somewhere safe).
- **Default region name** - type something like `us-east-1` (or whichever
  region you normally use).
- **Default output format** - just press Enter to leave it blank.

### 6.2 Find your AWS Account ID

Log into the AWS Console in your browser. Your Account ID (a 12-digit
number) is shown when you click your account name in the top-right corner.
Write it down - you'll need it in the next step.

### 6.3 Create a container registry and push your image

In the commands below, replace `123456789012` with your real 12-digit
Account ID, and `us-east-1` with your real region if different.

```
aws ecr create-repository --repository-name bank-marketing-api --region us-east-1
```

```
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 123456789012.dkr.ecr.us-east-1.amazonaws.com
```

```
docker tag bank-marketing-api:latest 123456789012.dkr.ecr.us-east-1.amazonaws.com/bank-marketing-api:latest
```

```
docker push 123456789012.dkr.ecr.us-east-1.amazonaws.com/bank-marketing-api:latest
```

Run each line one at a time and wait for it to finish. The last command
(the push) may take a few minutes depending on your internet speed.

### 6.4 Deploy it using App Runner (through the AWS Console - easiest for a first try)

1. Log into the AWS Console in your browser.
2. In the search bar at the top, type **"App Runner"** and click it.
3. Click the orange **Create service** button.
4. Under "Repository type", choose **Container registry**.
5. Under "Provider", choose **Amazon ECR**.
6. Click **Browse** and select the `bank-marketing-api` repository, then
   the `latest` image tag.
7. Click Next. Under **Deployment settings**, choose **Automatic**
   (this means any future image you push will redeploy automatically).
8. Click Next. Give your service a name, e.g. `bank-marketing-api`.
9. Under **Port**, type `8000` (this must match the Dockerfile).
10. Under CPU/Memory, choose the smallest option (1 vCPU / 2 GB) - this is
    more than enough for this model and keeps costs low.
11. Click Next, review everything, then click **Create & deploy**.
12. Wait a few minutes. The status will change from "Operation in progress"
    to **"Running"**.
13. Once running, you'll see a **Default domain** URL, something like
    `https://xxxxxxxxxx.us-east-1.awsapprunner.com`. This is your live,
    public prediction API.

### 6.5 Test your live AWS deployment

Open your browser and go to:

```
https://xxxxxxxxxx.us-east-1.awsapprunner.com/docs
```

(using your actual App Runner URL). Test it exactly the same way as
Part 4.3. If it responds correctly, your model is now genuinely running in
the cloud - this is a great screenshot for your submission.

### 6.6 Important - turn it off when you're done

App Runner charges for the compute time it uses. Once you've tested it and
taken your screenshots:

1. Go back to the App Runner console.
2. Select your service.
3. Click **Actions → Pause** (to stop charges but keep it for later) or
   **Actions → Delete** (to remove it completely).

Don't leave it running unnecessarily.

### 6.7 (Optional, for a more complete architecture) Upload data/models to S3

To match the full architecture described in your Task 6 write-up:

```
aws s3 mb s3://your-unique-bucket-name-here
aws s3 cp ..\..\data\bank-additional-full.csv s3://your-unique-bucket-name-here/data/
aws s3 cp ..\..\outputs\models\ s3://your-unique-bucket-name-here/models/ --recursive
```

(bucket names must be globally unique across all of AWS, so pick something
specific, e.g. `donashan-bank-marketing-2026`)

---

## PART 7: What to screenshot for your submission

If your lecturer wants proof of a working deployment, good screenshots to
include are:

1. The terminal after Script 2 finishes, showing all 5 models trained.
2. The `/docs` page in your browser with a successful prediction result
   (either local or the live AWS one).
3. The AWS App Runner console showing your service status as "Running".
4. The output of `test_api.py` showing both example predictions.

---

## PART 8: Troubleshooting - common errors and fixes

| Problem | Fix |
|---|---|
| `'python' is not recognized` | Python wasn't added to PATH during install. Reinstall Python and tick "Add Python to PATH". |
| Scripts won't run / "execution policy" error | See section 2.1 above - run PowerShell as Administrator and set the execution policy. |
| `pip install` fails or hangs | Make sure `(venv)` is showing in your terminal first. If not, run `venv\Scripts\activate` again. |
| `No such file or directory: ../data/...` | You're running the script from the wrong folder. Make sure you ran `cd code` first, and you're inside the `code` folder when running scripts 01-04. |
| API won't start / port already in use | Another program is using port 8000. Either close it, or run `uvicorn main:app --port 8001` instead and use that port in your browser. |
| Docker commands fail with "Cannot connect to the Docker daemon" | Docker Desktop isn't running. Open it from the Start Menu and wait for the whale icon to show it's ready. |
| `aws ecr get-login-password` fails | Check you ran `aws configure` correctly in Part 6.1, and that your Access Key hasn't expired or been deleted in the AWS Console. |
| App Runner deployment fails / crashes on startup | Double-check the Port field was set to `8000` during setup - this is the most common mistake. |
| Everything feels slow | Normal - your computer only has to do this once. All trained models and charts are saved permanently in the `outputs` folder, so you never need to retrain unless you want to. |

---

You do not need to complete Parts 5 and 6 (Docker and AWS) to have a
complete Question 1 submission on paper - the Word document already
describes this architecture in full and script 05_api already proves the
model works as a real API. Parts 5 and 6 are for if you want to actually
show a live, working cloud deployment, which will make your submission
stand out further if you have the time to do it.
