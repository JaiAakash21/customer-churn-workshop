# Gemini Practice Pack

## 1. Project identity

**Title:** Customer Churn Prediction and Customer Segmentation Using Machine Learning

**Team:** Three members

**Format:** Online project demonstration

**Date:** 22 December 2026

**Presentation:** 10 minutes, followed by 3 minutes of questions

**Your recommended role:** Speaker 2 — Modeling and Performance Evaluation

You should explain the machine-learning pipeline, the proposed Voting Ensemble, the evaluation metrics, and the meaning of the results. This role suits you because you have worked through the implementation and can answer technical questions with evidence.

## 2. One-minute project explanation

Telecom companies lose customers without sufficient warning. Our project builds an early-warning system that predicts which customers are likely to churn and segments customers into groups so that retention teams can choose a more suitable action. We use the IBM Telco Customer Churn dataset, compare several classification models, propose a soft Voting Ensemble, and use K-Means clustering to add customer profiles.

The final model is not presented as an automatic decision-maker. It is a decision-support tool that helps a retention team prioritize outreach.

## 3. Problem statement

Telecom companies need to identify customers who may leave before they actually churn. Manual monitoring and generic discounts are reactive and inefficient. The goal is to predict churn risk from customer service, contract, billing, and tenure information, then use customer segmentation to support targeted retention strategies.

## 4. Dataset details

- Source: IBM Telco Customer Churn public sample dataset
- Records: 7,043 customers
- Original fields: 21 columns, including customer information, services, contract, billing, and churn status
- Target: `Churn`, converted into `ChurnFlag`, where 1 means churn and 0 means no churn
- Churn rate in this run: 26.54%
- Important clarification: this is a historical public dataset, not a live real-time feed
- Source URL: `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`

## 5. Data preparation

1. Load the CSV with Pandas.
2. Convert blank values in `TotalCharges` to missing numeric values.
3. Remove `customerID` because it is an identifier and should not drive prediction.
4. Convert the target `Churn` into a binary `ChurnFlag`.
5. Create `ServiceCount`, the number of subscribed services.
6. Create `MonthlyToTotalRatio` as a simple billing-behaviour feature.
7. Impute missing numeric values with the median.
8. Impute missing categorical values with the most frequent value.
9. One-hot encode categorical variables.
10. Scale numeric variables.
11. Perform these transformations inside a scikit-learn `ColumnTransformer` and `Pipeline` to reduce data leakage.
12. Use a stratified 80/20 train-test split so the churn proportion is preserved.

## 6. Models

### Baselines and comparison models

- Logistic Regression with balanced class weights
- Random Forest with balanced class weights
- Gradient Boosting Classifier

### Proposed model

The proposed model is a **soft Voting Ensemble** combining class-weighted Logistic Regression and Random Forest. Soft voting averages the probability outputs of the component models. This combines the interpretability and linear decision boundary of Logistic Regression with the non-linear pattern detection of Random Forest.

## 7. Why accuracy is not the main metric

Only 26.54% of records are churners. A model that predicts “no churn” for almost everyone may achieve apparently good accuracy while missing the customers who matter most. Therefore we focus on:

- **Precision:** among flagged customers, how many actually churned?
- **Recall:** among actual churners, how many did we identify?
- **F1:** balance between precision and recall
- **ROC-AUC:** ranking quality across classification thresholds
- **PR-AUC:** especially informative when the positive class is less common
- **Confusion matrix:** direct view of true positives, false positives, true negatives, and false negatives

## 8. Actual results from the completed run

| Model | Test precision | Test recall | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.504 | 0.783 | 0.614 | 0.841 | 0.633 |
| Random Forest | 0.574 | 0.615 | 0.594 | 0.833 | 0.632 |
| Gradient Boosting | 0.674 | 0.524 | 0.590 | 0.846 | 0.665 |
| **Voting Ensemble** | **0.549** | **0.735** | **0.629** | **0.842** | **0.642** |

The Voting Ensemble was selected because it produced the highest test F1 score. Its five-fold cross-validation F1 mean was **0.635** with a standard deviation of **0.020**, which suggests reasonably stable performance for this workshop experiment.

Interpretation: the model found about 73.5% of the churners in the held-out test data. Its precision of 54.9% means the retention team would still need to prioritize or review alerts; not every flagged customer will leave.

## 9. Customer segmentation

K-Means clustering uses:

- Tenure
- Monthly charges
- Total charges
- Service count

The project uses four clusters. The silhouette score is **0.419**, indicating useful but not perfect separation. The current segment summary is:

| Cluster | Customers | Churn rate | Average tenure | Average monthly charge | Suggested action |
|---:|---:|---:|---:|---:|---|
| 0 | 1,080 | 5.5% | 53.9 months | 32.93 | Loyalty rewards and annual-plan upgrade |
| 1 | 2,216 | 44.7% | 17.0 months | 80.02 | Onboarding support and service education |
| 2 | 1,939 | 15.1% | 59.4 months | 92.85 | Targeted discount or contract migration |
| 3 | 1,808 | 29.1% | 9.4 months | 34.95 | Technical support and personalized bundle |

The segmentation is useful because a churn probability answers “who may leave?”, while a segment helps answer “what kind of intervention may be appropriate?” These actions are business recommendations for the prototype and would need validation with a real telecom retention team.

## 10. System workflow

```text
IBM CSV dataset
        ↓
Pandas cleaning and feature engineering
        ↓
ColumnTransformer: imputation, encoding, scaling
        ↓
Stratified train/test split
        ↓
Model comparison and five-fold cross-validation
        ↓
Proposed Voting Ensemble
        ↓
Churn probability, risk flag, and evaluation metrics
        ↓
K-Means customer profiles
        ↓
Streamlit dashboard and retention recommendations
```

## 11. Streamlit demo sequence

1. Open the ChurnLens app.
2. Explain that it uses the saved trained model.
3. Enter a short-tenure customer.
4. Choose month-to-month contract, higher monthly charges, electronic-check payment, and limited support services.
5. Click **Predict churn risk**.
6. Point out the probability and whether the customer is high risk.
7. Explain that the result is a prioritization signal, not a final business decision.
8. Show the customer segment summary and connect one segment to one retention action.
9. Close with the model metrics and limitation statement.

## 12. Your speaking script — Speaker 2

“Thank you. I will explain our modeling approach and performance evaluation.

We compared Logistic Regression, Random Forest, and Gradient Boosting. Logistic Regression gives us a strong and relatively interpretable baseline. Random Forest can capture non-linear relationships and interactions between services, charges, and contracts. Gradient Boosting provides another strong tree-based comparison.

Our proposed model is a soft Voting Ensemble that combines class-weighted Logistic Regression and Random Forest probabilities. Class weighting is important because churners are the minority class. Soft voting allows both models to contribute to the final probability instead of relying on only one model.

We used a stratified train-test split and five-fold stratified cross-validation. We did not rely on accuracy alone because only 26.54 percent of the customers churned. Our main metrics are precision, recall, F1, ROC-AUC, PR-AUC, and the confusion matrix.

The Voting Ensemble achieved the best test F1 score of 0.629. Its recall was 0.735, precision was 0.549, ROC-AUC was 0.842, and PR-AUC was 0.642. Its cross-validation F1 mean was 0.635 with a standard deviation of 0.020.

The recall means that the model identified about 74 percent of the churners in the held-out test set. The precision means that some flagged customers will not churn, so the system should prioritize retention outreach rather than automatically apply an offer to everyone.

We also applied K-Means clustering using tenure, monthly charges, total charges, and service count. Four clusters were created and the silhouette score was 0.419. The purpose of clustering is to make the prediction more actionable. A risk score tells us who may churn, while a customer segment helps us decide what type of intervention may be suitable.

Our current system is a workshop prototype using historical public data. A production system would need current company data, threshold calibration based on retention cost, monitoring for data drift, and fairness checks. I will now hand over to the next speaker for the Streamlit demonstration.”

## 13. Full presentation order

### Speaker 1, 0:00–3:00

Problem, business motivation, dataset, churn imbalance, cleaning, feature engineering, and EDA.

### Speaker 2, 3:00–7:00

Models, proposed Voting Ensemble, metrics, actual results, cross-validation, and clustering purpose.

### Speaker 3, 7:00–10:00

Streamlit demo, customer segment actions, limitations, and conclusion.

## 14. Likely judge questions and answers

### Why did you choose this project?

It is practical, easy to understand, and demonstrates cleaning, classification, imbalance-aware evaluation, ensembles, pipelines, clustering, and deployment in one focused problem.

### Why is churn prediction useful?

It gives the company an opportunity to contact a customer before the customer leaves. The model supports prioritization; it does not replace the retention team.

### Why did you use a Voting Ensemble?

Logistic Regression and Random Forest capture different types of patterns. Soft voting combines their probability estimates and achieved the best F1 score in our comparison.

### Why not choose the model with the highest ROC-AUC?

Gradient Boosting had a slightly higher ROC-AUC, but the Voting Ensemble had the best F1 and stronger recall-precision balance for our chosen operating goal. Model selection should match the business objective, not one metric in isolation.

### Why is recall important?

A false negative is a customer who was likely to churn but was not flagged. Missing such a customer can lose the opportunity for retention, so recall matters. However, precision also matters because outreach has a cost.

### What is data leakage and how did you reduce it?

Data leakage occurs when information from outside the training fold influences model learning. We placed imputation, encoding, and scaling inside a scikit-learn pipeline and used cross-validation on the training data.

### Why did you use clustering?

Classification predicts risk, but clustering creates groups with similar characteristics. This supports different retention actions for different customer profiles.

### Is the dataset real-time?

No. It is a historical public IBM sample dataset. The model architecture could later receive current CRM data through scheduled ingestion or a live data service.

### What are the limitations?

The dataset is public and historical, the model is not calibrated for a specific company’s costs, clustering is exploratory, and the retention actions require business validation. Production use would also require drift monitoring and fairness testing.

### How would you improve it?

Use recent company data, tune the probability threshold using the cost of false positives and false negatives, add probability calibration, compare with advanced gradient-boosting models, monitor drift, and run an A/B test to measure whether retention actions actually reduce churn.

## 15. Final sentence to memorize

“Our project combines a churn-risk prediction with actionable customer segmentation: the model identifies who may leave, and the segments help explain what type of retention action may be appropriate.”

