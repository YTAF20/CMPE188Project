# Maternal Health Risk Prediction (CMPE 188)

This project trains machine learning models to flag pregnant patients who are at high risk of complications, using six routine health measurements. It also checks whether the model works equally well for patients of different ages, and which measurements drive its predictions.

## The data

`data/12_maternal_health_risk_train.csv` has 861 patient records. Each row is one patient:

| Column | Meaning |
|---|---|
| `Age` | Age in years |
| `SystolicBP` | Upper blood pressure number (mmHg) |
| `DiastolicBP` | Lower blood pressure number (mmHg) |
| `BS` | Blood sugar (mmol/L) |
| `BodyTemp` | Body temperature (°F) |
| `HeartRate` | Resting heart rate (beats per minute) |
| `RiskLevel` | The label we predict: `low risk`, `mid risk` or `high risk` |

There are no missing values.

## Steps

Steps 1 to 3 are in `notebooks/01_eda_cleaning.ipynb`.

1. Clean the data. Two records have a heart rate of 7 bpm, which is impossible, so we drop them. We keep the 432 duplicate rows because our project feedback asked us to use all records. We merge `low risk` and `mid risk` into `not high risk`, so the model predicts high risk or not. This leaves 859 records: 628 `not high risk` and 231 `high risk`.
2. Explore the data with histograms, box plots and a correlation heatmap.
3. Split the data 80/20 into `data/train_clean.csv` (687 rows) and `data/val_clean.csv` (172 rows). The split is stratified so both files have the same share of high-risk patients, and `random_state=42` keeps it the same every run.

Steps 4 to 8 are in `notebooks/02_modeling_fairness_interpretability.ipynb`.

4. Add three features: pulse pressure (systolic minus diastolic), mean arterial pressure, and a high blood sugar flag (8 mmol/L or more).
5. Compare logistic regression, random forest, k-nearest neighbors and gradient boosting with 5-fold cross-validation. Only about a quarter of patients are high risk, so we report balanced accuracy and macro-F1 as well as accuracy. The best model by macro-F1 is tested on the validation file.
6. Audit fairness by age group (under 20, 20-34, 35+), since the data has no race, income or location columns. For each group we report the missed rate, false alarm rate and precision, with 95% confidence intervals because the groups are small.
7. Try a fairness mitigation: a separate decision threshold for each age group, chosen on the training data so that at most 10% of each group's high-risk patients are missed.
8. Use permutation importance to see which measurements the model relies on, and break down its errors by type and age group.

## Results

Cross-validation scores on the training file, from the latest run of notebook 02:

| Model | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| Gradient boosting (selected) | 0.942 | 0.921 | 0.924 |
| Random forest | 0.934 | 0.924 | 0.917 |
| K-nearest neighbors | 0.900 | 0.866 | 0.870 |
| Logistic regression | 0.852 | 0.793 | 0.803 |

On the validation file, gradient boosting gets 0.936 accuracy and 0.917 macro-F1, and catches 39 of 46 high-risk patients. Blood sugar is the most important measurement, followed by systolic blood pressure. The high blood sugar flag is never used because the model already has the exact blood sugar value.

### Fairness

On the validation file, the model misses 25% of high-risk patients under 20, compared to about 13% for the older groups. The groups are small (8 to 23 high-risk patients each), so the confidence intervals overlap.

The gap is clearer in cross-validation where identical rows are kept in the same fold, so the model is never tested on a copy of a row it trained on. There the model misses 48% of high-risk teens (14 of 29) compared to about 15% for older patients. Every high-risk teen has a fever, but only about half have high blood sugar or blood pressure, while about 90% of high-risk older patients do. Most of the data is older patients, so the model learns their pattern. A quarter of teens who are not high risk also have a fever, and there are only 21 distinct high-risk teens in the dataset.

The per-group thresholds cut missed high-risk patients from 7 to 4 of 46, with accuracy going from 0.936 to 0.930. All three newly caught patients are 35+. The teen gap does not close, because the missed teens get a probability near 0. We also tried giving high-risk teens more weight in training and adding fever features, but neither helped much. Fixing this would need more data on teen pregnancies.

### Results with duplicates removed

Because we keep duplicate rows, 132 of the 172 validation rows also appear in the training data. In an earlier version of notebook 02 (before feature engineering), removing duplicates before the split dropped the best macro-F1 from 0.910 to 0.817, so our main scores are likely optimistic.

### Limitations

- The main results are probably too optimistic because duplicate rows are kept, which affects both the validation file and cross-validation.
- Merging `mid risk` into `not high risk` means the model can't tell mid-risk patients apart from low-risk ones.
- Age is the only fairness check possible with this data, and age is also one of the model's inputs.
- The model misses about half of high-risk teens on an honest test, and none of the mitigations we tried fixed this.

## Repository layout

```
data/
  12_maternal_health_risk_train.csv   original data, never modified
  train_clean.csv                     training set (made by step 3)
  val_clean.csv                       validation set (made by step 3)
notebooks/
  01_eda_cleaning.ipynb               cleaning, charts, train/validation split
  02_modeling_fairness_interpretability.ipynb   features, models, fairness audit and mitigation, importance, errors
src/
  clean.py                            the same cleaning and split as a script
```

## How to run it

You need Python 3 and these packages:

```
pip install pandas scikit-learn matplotlib seaborn jupyter
```

1. Run `notebooks/01_eda_cleaning.ipynb` from top to bottom. It writes the two cleaned files to `data/`. It also works in Google Colab once the project folder is uploaded. You can also run `python src/clean.py` from the project folder to make the same files without opening the notebook.
2. Run `notebooks/02_modeling_fairness_interpretability.ipynb` from top to bottom.

If you change the cleaning, change it in both notebook 01 and `src/clean.py`, since notebook 01 has its own copy of the `clean()` function.
