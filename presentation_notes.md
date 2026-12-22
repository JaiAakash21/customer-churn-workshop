# 10-minute presentation notes

## Team delivery

- **Speaker 1, minutes 0–3:** problem, objective, dataset, cleaning, and EDA.
- **Speaker 2, minutes 3–7:** pipeline, baseline models, proposed Voting Ensemble, and metrics.
- **Speaker 3, minutes 7–10:** Streamlit demo, customer segments, business actions, limitations, and conclusion.

All three members should join the online meeting before the scheduled demonstration on **22 December 2026**.

## Recommended role for you

You should take **Speaker 2 — Modeling and performance evaluation**. You have worked through the implementation, so this role lets you explain the pipeline, why the Voting Ensemble was proposed, and what the metrics actually mean. It is the strongest role for handling technical judge questions while still connecting the model to the business problem.

## Opening

“A telecom company does not need a list of customers who already left. It needs an early-warning system that identifies customers at risk while there is still time to retain them.”

## Slide plan

1. **Problem:** churn is costly and reactive retention is inefficient.
2. **Data:** IBM Telco Customer Churn, roughly 7,000 customers, service, contract, billing, and demographic fields.
3. **Cleaning:** convert blank `TotalCharges` values to missing values, remove the identifier, encode categories, and impute inside the pipeline.
4. **Modeling:** compare Logistic Regression, Random Forest, and Gradient Boosting with stratified cross-validation.
5. **Evaluation:** report precision, recall, F1, ROC-AUC, PR-AUC, and the confusion matrix. Accuracy alone is not enough because churn is the minority class.
6. **Segmentation:** K-Means groups customers using tenure, charges, total charges, and service count.
7. **Action:** connect each segment and high-risk score to a retention action, such as onboarding support, a contract upgrade, a service-bundle offer, or technical support.
8. **Demo:** score one customer in Streamlit and show the risk probability.

## Required conclusion

“The proposed Voting Ensemble achieved an F1 score of 0.629, recall of 0.735, and ROC-AUC of 0.842 on the held-out test set. The result is useful as an early-warning aid, while the customer segments convert predictions into practical retention actions.”

## Complete 10-minute script

### Speaker 1 — Problem, dataset, and preparation, 0:00–3:00

“Good morning/afternoon everyone. Our project is titled **Customer Churn Prediction and Customer Segmentation Using Machine Learning**.

Telecom companies lose customers without sufficient warning. If a customer leaves, the company loses recurring revenue and must spend more to acquire a replacement. Our objective is to build an early-warning system that predicts which customers are likely to churn and groups customers into useful segments for targeted retention.

We used the public IBM Telco Customer Churn dataset. It contains 7,043 customer records with information about tenure, contract type, internet service, payment method, monthly charges, total charges, and whether the customer churned.

The churn rate is 26.5 percent, so churners are the minority class. This is important because a model can look accurate simply by predicting that most customers will not churn.

During preparation, we removed the customer identifier, converted blank TotalCharges values into missing values, and created useful features such as ServiceCount and MonthlyToTotalRatio. Categorical values are one-hot encoded and numeric values are imputed and scaled inside a scikit-learn pipeline. This prevents preprocessing information from leaking from the test set into training.

Our first visualizations showed how churn varies with monthly charges, tenure, contract type, and service choices. These patterns motivated us to combine prediction with segmentation rather than produce only a yes-or-no answer.

Now I will hand over to [Member 2] to explain the models and evaluation.”

### Speaker 2 — Modeling and evaluation, 3:00–7:00

“Thank you. We compared three baseline models: Logistic Regression, Random Forest, and Gradient Boosting. Our proposed model is a soft Voting Ensemble that combines class-weighted Logistic Regression and Random Forest probabilities.

We used a stratified train-test split and five-fold stratified cross-validation. We focused on precision, recall, F1, ROC-AUC, and PR-AUC rather than accuracy alone. Recall is especially important because missing a customer who is likely to churn can mean losing the opportunity to intervene.

The Voting Ensemble was the best model in our experiment. On the held-out test set, it achieved an F1 score of 0.629, recall of 0.735, precision of 0.549, ROC-AUC of 0.842, and PR-AUC of 0.642. Its five-fold cross-validation F1 mean was 0.635 with a standard deviation of 0.020.

The recall means that the model identifies about 74 percent of the churners in the test set. The precision shows that retention teams would still need to prioritize or review the alerts, because not every flagged customer will leave. That trade-off is more useful for this problem than maximizing raw accuracy.

We also used K-Means clustering on tenure, monthly charges, total charges, and service count. The four clusters had a silhouette score of 0.419, which indicates useful separation for a workshop prototype. The segments allow the business to connect a risk prediction to a possible action instead of sending the same offer to every customer.

I will now hand over to [Member 3] for the live demo and business interpretation.”

### Speaker 3 — Demo, segments, and conclusion, 7:00–10:00

“Thank you. This is our Streamlit demonstration interface, called ChurnLens.

On the left, we enter a customer’s tenure, monthly charges, total charges, contract type, internet service, payment method, billing preference, and technical-support status. When we click Predict Churn Risk, the trained pipeline returns a churn probability.

For this example, we can show a month-to-month customer with relatively short tenure, higher monthly charges, and electronic-check payment. The result is a probability rather than only a label. If the probability is above our demonstration threshold, the dashboard recommends prioritizing retention outreach.

On the right, we show the customer segment summary. One segment has short tenure and a higher churn rate, so an onboarding or service-education intervention may be appropriate. Another segment has longer tenure and lower churn, so loyalty rewards or an annual-plan upgrade may be more suitable. A segment with higher charges may benefit from a targeted contract or bundle offer.

The main limitation is that this is a public historical dataset, not a live telecom CRM feed. In a production system, we would use recent company data, calibrate the threshold using the financial cost of false positives and false negatives, monitor model drift, and check fairness across customer groups.

To conclude, our proposed Voting Ensemble achieved F1 of 0.629, recall of 0.735, and ROC-AUC of 0.842 on the held-out test data. The prediction identifies customers who may need attention, while clustering helps decide what kind of retention action is appropriate. Thank you. We are ready for your questions.”

## Short handoff lines

- Speaker 1 to Speaker 2: “I’ll now hand over to [Member 2] to explain the models and evaluation.”
- Speaker 2 to Speaker 3: “I’ll now hand over to [Member 3] for the live demo and business interpretation.”

## Questions to prepare for

- **Why not use accuracy?** A model can achieve high accuracy by predicting “no churn” too often. Recall and F1 reveal whether we find likely churners.
- **Why use a pipeline?** Imputation, encoding, and scaling are learned inside each training fold, reducing leakage.
- **Why clustering?** A risk score says who is at risk; segmentation helps decide what intervention is appropriate.
- **Is this real-time?** The supplied dataset is historical. The architecture can later receive current CRM records through a scheduled or streaming ingestion layer.
- **What is the limitation?** This is a public sample dataset; a production deployment would require recent company data, calibrated thresholds, fairness checks, monitoring, and cost-based validation.

