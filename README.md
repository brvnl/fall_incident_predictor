# ML & Data Science: Take-Home Assignment

## Introduction

For this exercise, the first analysis has been to investigate how to have the higher impact with the smallest scope. To do so, I checked the numbers below (as per the README file):

| Incident Type | % of Claims | Avg Cost per Incident | Out of 100 events |
|---|---|---|---|
| Return-to-hospital (RTH) events | ~7% | ~$20,000 | ~$140000 |
| Medication errors | ~10% | ~$5,000 | ~$50000 |
| Falls | ~13% | ~$3,500 | ~$45500 |
| Wounds / pressure injuries | ~7% | ~$4,000 | ~$28000 |
| Elopement / wandering | ~5% | ~$2,500 | ~$12500 |
| Altercations | ~2% | ~$2,500 | ~$5000 |

Falls are the most common type of accident. Return-to-hospital (RTH) events are less frequent, but have higher monetary impact.

We choose to focus on exploring falls for the following reasons:

1. Highest rate of incidents (1st);
2. Considerable monetary impact (3rd);
3. Good features candidates present in the data: ICDs, medications, vitals etc.

Event thought the insurance is provided for facilities, we choose to calculate incident probability at resident level. This way, facility incident probability can be aggregated from its residents. In summary, we formulate the following classification problem:

- Given the past diagnostics, needs, therapies and vitals for the resident, what is the chance of a fall incident?

The full code used for the experiments is available at src/analisys.ipynb.

## Dataset

To create the dataset the first point is to distinguish between positive (falls) and negative examples. While the first can be directly obtained from the incidents dataset, the second is not so straight forward.

Given so, we approach it as follows: 1. Consider for negative samples all the residents who never had a fall event; 2. From these residents, sample vitals measurements and calculate the same as positive classes using measurement time as event time.

## Features

For the classification problem we calculate the following features on top of the original data.

### Resident

We compare the birth date to the event date and then calculate the "age_at_incident" feature. The hypothesis is that elderly residents have higher chance of fall.

### Vitals

From vitals measurements we use "BP - Systolic", "Pain Level" and "Weight" up to 1 day previous to the event. We assume low BP can lead to faint events, while high BP and pain can lead to loss of consciousness. For the weight we assume it is more related to the caregiver, as the higher the weight the harder it becomes for the caregiver to intervene.

### Incidents

From the incidents dataset we use the target variable Fall, derived from incident_type. We also use the week of the year of the incident, derived from occurred_at, to try to capture temporal seasonality.

### Diagnoses

Pre-existing diagnoses are probably the highest correlated metric to falls. Many diseases are related to loss of mobility, conscience or high levels of pain.

As there are many ICDs, to simplify the problem, we choose the ICDs which have at least 100 fall events on the incident dataset. Then we transform the original categorical data to One Hot Encoding to be able to use it on "numerical only" type of models.

> Note: As in the vitals, we only use the ICDs diagnoses up to the incident date.

### Medications

We tried to explore medications usage previous to fall events, assuming some medications are also impactfull on falls. Even though it shows potential in initial analysis, we decided to not use it for now because there is no unique ID for the meds, and description field is open text, leading to too many inconsistencies.

We can use an LLM here to extract medication and dosage from the description in the future.

### Needs

Needs are often related to the ICDs, being a good candidate to provide valuable insights. Checking the data, we see a similar problem to the medications: Many similar "need_type" values with different writen standards (open text).

As the domain for this case is smaller, we provided the values to an LLMs and asked it to cluster into reasonable categories. The results are given in generated_needs_descriptions.csv, prompt used is given on translating_needs.txt.

### Therapy

Possible therapies available in the dataset are OT (Occupational Therapy), PT (Physical Therapy) and ST (Speech Therapy). We assume PT may have high impact on falls, as it can be associated with muscle weakness. We provide this information to the model as One Hot Encoded.

## Experiments

For the experiments we use 2629 positive samples by combining residents with fall incidents, and 68417 negative samples by combining residents with vitals dataset. 

In total we have 71046 samples, which we split in train/test using stratified randomized split, with 20% reserved for tests.

For initial tests, we explore simple classification models, logistic regression and decision tree, to facilitate model interpretation. These models were always trained with class_weight='balanced'. Also, fields have been scaled before feed to the model training.

### 1. Experiment 1

In this exercise we used all available ICDs. Both classifiers obtained perfect recall/precision, but checking the decision tree we see that the function is too basic:

```text
|--- ICD_T84.89XA <= 2.44
|   |--- ICD_I50.22 <= 2.51
|   |   |--- class: 0
|   |--- ICD_I50.22 >  2.51
|   |   |--- class: 0
|--- ICD_T84.89XA >  2.44
|   |--- class: 1
```

Even though the classifiers reach perfect scores, we can see they do it out of luck, heavilly based on dataset bias.

### 2. Experiment 2

In this experiment we consider only ICDs with at least 100 fall incidents. In this case we can see improvements on the tree already (see exp2_decisionrules.txt), as the tree evolved in complexity and also on the diversity of features used. In terms of performance the train score is almost perfect (see exp2_confusionmatrix.txt), while test gets:

- Negative / Positive Recall: 0.9897 / 0.7639
- Negative / Positive Precision: 0.9916 / 0.7235

In this model we see the following opportunities:

- A simple model is able to learn near perfect score on training, meaning decision boundaries seem easy to draw from data.
- Drop on performance on test looks like overfiting. Also, the tree now looks too complex. Regularization should help fixing both.

### 3. Experiment 3

For this test we insist on the Decision Tree algorithm, but now enhancing the training process. We adopt grid search to find optimal hyperparameters together with Stratified Shuffle Split cross validation with 5 folds. The parameter space is given below:

```text
'ccp_alpha':[0, 0.1, 0.01, 0.001, 0.0001, 0.00001],
'min_impurity_decrease':[0, 0.1, 0.01],
'max_leaf_nodes':[None, 100, 500, 1000],
```

Results are given in exp3_confusionmatrix.txt. No significant improvement has been observed in the scores, which points the investigation to more rounds of feature improvements.

## Conclusions

Falls are relatively easy to be predicted based on the available data. Selected ICDs together with vitals are very predictive. This model can be used to evaluate the claim risk at the facilities, and either rejecting insurance to high risk facilities or dinamically adjusting the collected premium based on the risk.

## Future work

I would spend more time preparing the medication data with the help of LLMs. Then revise the list of relevant ICDs together with an SME, to make sure model rules are relevant and strongly supported by the business. Finally, once fully confident on the features, I'd explore more robust models such as XGBoost to improve classification performance.
