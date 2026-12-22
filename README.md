# Customer Churn Prediction and Segmentation

Workshop project for Applied ML with Python.

## Workshop submission details

- Team size: 3 members
- Demonstration mode: online
- Demonstration date: 22 December 2026
- Presentation time: 10 minutes
- Questions: 3 minutes
- One form submission is required per team

Suggested team roles:

1. **Member 1 — Problem and data:** introduce the business problem, dataset, cleaning, and EDA.
2. **Member 2 — Modeling:** explain the pipeline, proposed Voting Ensemble, and model comparison.
3. **Member 3 — Demo and insights:** show the Streamlit prediction, customer segments, evaluation, limitations, and conclusion.

## Project title

**Customer Churn Prediction and Customer Segmentation Using Machine Learning**

## Problem statement

Telecom companies lose customers without sufficient warning, increasing customer-acquisition costs. This project predicts which customers are likely to churn and groups customers into actionable segments so a retention team can prioritize outreach and design more relevant offers.

## Dataset

Public IBM Telco Customer Churn sample dataset, approximately 7,000 customer records and 21 columns:

`https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`

The dataset is historical rather than a live real-time feed. Run `python src/download_data.py` to download it reproducibly.

## Live demo and source repository

- Live demo: `https://customer-churn-workshop-wgxw9svqueah7dwax7jpfq.streamlit.app/`
- Source code: `https://github.com/JaiAakash21/customer-churn-workshop`

## Sample judge demo video

`demo_video/ChurnLens-sample-judge-demo.mp4` is a two-minute narrated walkthrough for practice. It uses illustrated screens and real project metrics. The sample 49.3% probability came from the deployed app's default form during verification. For the workshop, show the live app URL above or record the app running in your browser if a screen recording is required.

The spoken text is in `demo_video/narration.txt`. `demo_video/make_video.py` regenerates the video; it requires `edge-tts`, `imageio-ffmpeg`, and Pillow in addition to the project requirements.

For a website based walkthrough, use `demo_video/ChurnLens-live-website-walkthrough.mp4`. It is a narrated sequence of captures from the deployed app showing inputs, the actual 73.6% example prediction, model metrics, and the customer segment table. Follow `demo_video/live_walkthrough_script.txt` when practicing. The website captures are arranged as timed steps; this file is not a continuous screen recording.

## What this project demonstrates

- Pandas cleaning, exploratory analysis, and feature engineering
- A scikit-learn `ColumnTransformer` and `Pipeline`
- Baseline Logistic Regression, Random Forest, Gradient Boosting, and soft Voting models
- Imbalance-aware evaluation using precision, recall, F1, ROC-AUC, and PR-AUC
- K-Means customer segmentation with silhouette score
- A Streamlit demo for individual churn scoring and segment-level retention actions

## Proposed model and performance evaluation

The proposed model is a **soft Voting Ensemble** combining class-weighted Logistic Regression and Random Forest. It is compared with Logistic Regression, Random Forest, and Gradient Boosting baselines. Because churn is the minority class, the primary evaluation measures are recall, precision, F1, ROC-AUC, and PR-AUC, supported by a confusion matrix and five-fold stratified cross-validation. K-Means segmentation is evaluated with the silhouette score.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/download_data.py
python src/train.py
streamlit run app.py
```

The training script writes model artifacts and evaluation outputs to `artifacts/`. The generated `artifacts/metrics.json` contains the actual scores to use in the presentation; do not invent result numbers before running the script.

## Presentation angle

The key message is not simply “predict churn.” It is: **use a calibrated risk score and customer segments to decide who should receive retention attention first and why.**

Suggested 10-minute flow:

1. Problem and business impact — 1 minute
2. Dataset and churn distribution — 1 minute
3. Cleaning, feature engineering, and EDA — 1.5 minutes
4. Pipeline and models — 2 minutes
5. Metrics and confusion matrix — 2 minutes
6. Segments and retention actions — 1.5 minutes
7. Demo and conclusion — 1 minute

