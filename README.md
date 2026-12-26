# Student Depression Prediction

**Live app:** https://student-depression-prediction-basedonfeatures.streamlit.app

This project predicts the Depression label already present in a student questionnaire dataset, using demographic, academic and lifestyle features. It predicts the dataset's label, not a clinical diagnosis.

## Dataset
- 4,464 students and 12 features.

## Final Model
- Logistic Regression with drop-first encoding and a decision threshold of 0.3.

## Test Result
- On the held-out test set, the model identified 342 of the 361 students labelled Yes (94.7%), missing 19.

## Workflow
- Preprocessing and EDA: univariate, bivariate and multivariate analysis of the input features.
- Statistical tests: t-tests for numerical features and chi-square tests for categorical features, with effect sizes.
- Train-test split (70:30). Logistic Regression models were trained with all features, without 'Health_condition' (based on the EDA findings), and with drop-first encoding.
- 5-fold cross-validation on the training set, comparing accuracy, ROC-AUC and Average Precision.
- Decision Tree, Random Forest and Gradient Boosting were compared with Logistic Regression. ROC-AUC was similar across models (about 0.98 to 0.999).
- Threshold chosen using training cross-validation, to avoid missing students labelled Yes. Moving from 0.5 to 0.3 caught 30 more Yes students at the cost of 44 more false Yes.
- The test set was used once, at the end, to check the final model (342 of 361 found, 19 missed, 26 false Yes).
- The final model is used in a Streamlit app that runs locally.
- The final model is deployed as a Streamlit app on Streamlit Community Cloud.

## Results

### 1. Effect of 'Health_condition' (Logistic Regression, 5-fold CV on training set)

| Model | Features | Accuracy | ROC-AUC | Average Precision |
|---|---|---|---|---|
| Model B | all except 'Health_condition' | 73.88% | 0.730 | 0.473 |
| Health-only | 'Health_condition' only | 88.96% | 0.948 | 0.845 |
| Model C | all 12 features | 96.99% | 0.992 | 0.986 |

- Always predicting "No" gives about 73% accuracy, and the Average Precision baseline is 0.269 (the share of Yes students).
- Model B is only slightly above these baselines.
- 'Health_condition' alone gives a large jump. Adding the other 11 features on top of it cuts mistakes from about 11 to about 3 per 100 students.

### 2. Algorithm comparison, all features (5-fold CV on training set)

| Algorithm | Settings | Accuracy | ROC-AUC | Average Precision |
|---|---|---|---|---|
| Logistic Regression | default | 96.99% | 0.992 | 0.986 |
| Decision Tree | default | 98.30% | 0.981 | 0.945 |
| Random Forest | default | 98.75% | 0.999 | 0.997 |
| Gradient Boosting | 100 trees, learning rate 0.1, depth 3 | 99.26% | 0.998 | 0.996 |

- ROC-AUC is very similar across the models (0.98 to 0.999), so the simpler Logistic Regression was chosen because its coefficients are easy to interpret.

### 3. Algorithm comparison without 'Health_condition' (ROC-AUC, 5-fold CV)

| Algorithm | Settings | ROC-AUC |
|---|---|---|
| Logistic Regression | default | 0.730 |
| Decision Tree | max depth 5 | 0.697 |
| Random Forest | 100 trees, max depth 7 | 0.752 |
| Gradient Boosting | 100 trees, learning rate 0.1, depth 3 | 0.743 |

- All four algorithms stay between about 0.70 and 0.75, which suggests the limit comes from the available features rather than the algorithm.
- A simple model (Logistic Regression) performed about as well as the more complex algorithms on this dataset, so it was chosen for being easier to explain.
- The depths above were chosen on this feature set (without 'Health_condition').

### 4. Choosing the threshold (Logistic Regression, 5-fold CV predictions on training set: 840 Yes, 2,284 No)

| Threshold | Missed Yes students | False Yes |
|---|---|---|
| 0.1 | 10 | 282 |
| 0.2 | 15 | 117 |
| 0.3 | 37 | 71 |
| 0.4 | 52 | 43 |
| 0.5 | 67 | 27 |
| 0.6 | 76 | 18 |
| 0.7 | 96 | 12 |

- Moving from 0.5 to 0.3 catches 30 more Yes students at the cost of 44 more false Yes. Going below 0.3 costs many more false Yes for each extra student caught, so 0.3 was chosen.

### 5. Final test-set check (Logistic Regression, 1,340 students, 361 labelled Yes)

| Threshold | Missed Yes | False Yes | Accuracy | Recall (Yes) |
|---|---|---|---|---|
| 0.5 (default) | 28 | 12 | 97.01% | 92.2% |
| **0.3 (chosen)** | **19** | **26** | **96.64%** | **94.7%** |

- The threshold was chosen on the training set only. The test set had also been used earlier to compare Logistic Regression models at the default 0.5 threshold, so it was not completely untouched during model comparison.

## App
The app has three tabs:
- **Predict:** enter the 12 survey inputs and get the model's result.
- **How it decides:** shows the model score (probability of Yes) against the 0.3 threshold.
- **About the data:** notes on the dataset and its limitations.

The app predicts the dataset's Depression label. It is not a medical diagnosis.

## Health_condition note

'Health_condition' has a very strong link with the target (Cramér's V = 0.81). Every student marked "Good" is labelled No and every student marked "Critical" is labelled Yes in this dataset.

- The dataset page says the data came from a Google Forms questionnaire, but it does not describe the exact question or what Good, Normal, Abnormal and Critical mean.
- It is not known when this feature was collected, who decided the category, or whether it was recorded after the depression label was known.
- This is not proven to be data leakage. It is a very strong feature with unclear origin, so results with it should be treated with caution.
- The model without 'Health_condition' is also reported, but it is not guaranteed to be free of similar issues.

## Limitations

- The model predicts the dataset's Depression label. It is not a clinical diagnosis and should not be used as one.
- It is not known how the Depression label was assigned (for example, by a doctor or by a questionnaire score).
- The results come from one dataset and have not been tested on students from other places or years. High cross-validation scores do not prove the model will work on new data.
- Without 'Health_condition', the models reach only about 0.70 to 0.75 ROC-AUC, so the remaining features carry limited information.
- The threshold of 0.3 is a choice that favors finding Yes students over avoiding false Yes. A different goal would need a different threshold.
- The model was trained on a dataset with limited ranges (for example CGPA from 2.25 to 4.00, age from 17 to 28) and fixed categories, so it cannot make reliable predictions outside them. The app limits inputs to these ranges.
- The test set was used for some earlier model comparisons, so it was not completely untouched.

## Run locally
1. Install the libraries: `pip install -r requirements.txt`
2. Run the app: `streamlit run apps.py`
