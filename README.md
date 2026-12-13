# Maternal Health Risk Prediction (CMPE 188)

This project trains machine learning models to flag pregnant patients who are at **high risk** of complications, using six routine health measurements. It also checks whether the model works equally well for patients of different ages, and which measurements drive its predictions.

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
| `RiskLevel` | The answer the model learns to predict: `low risk`, `mid risk` or `high risk` |

There are no missing values.

## What we do, step by step

**1. Clean the data** (`notebooks/01_eda_cleaning.ipynb`)

- **Remove impossible values.** Two records have a heart rate of 7 bpm, which can't happen in a living patient, so they are typos and we drop them.
- **Keep duplicate rows.** 432 rows are exact copies of other rows. Our project feedback asked us to use all records, so we keep them.
- **Turn three classes into two.** `low risk` and `mid risk` are merged into `not high risk`. The question the model answers becomes "is this patient high risk or not?"

That leaves 859 records: 628 `not high risk` and 231 `high risk`.

**2. Explore the data** (same notebook). Histograms, box plots and a correlation heatmap show how each measurement differs between high-risk and other patients.

**3. Split the data.** 80% of the records go to `data/train_clean.csv` (687 rows), which the models learn from. The other 20% go to `data/val_clean.csv` (172 rows), which we use to test them. The split is *stratified*, meaning both files keep the same share of high-risk patients, and `random_state=42` makes it the same every time.

Steps 4 to 8 are in `notebooks/02_modeling_fairness_interpretability.ipynb`.

**4. Add features.** We add three columns built from the existing measurements: pulse pressure (systolic minus diastolic), mean arterial pressure, and a high blood sugar flag (8 mmol/L or more). None of them use the answer, so they can't leak it.

**5. Compare models.** We train four common classifiers (logistic regression, random forest, k-nearest neighbors and gradient boosting) and compare them with *5-fold cross-validation*: the training file is split into five parts, and each model is trained on four and tested on the fifth, five times over. Because only about a quarter of patients are high risk, plain accuracy can look good even when the model misses high-risk patients. So we also report *balanced accuracy* and *macro-F1*, which weight both classes equally. The best model by macro-F1 is then tested on the validation file.

**6. Fairness audit.** The data has no race, income or location columns, so the only group we can compare is age. We use three age groups that matter in maternity care: under 20, 20–34, and 35+. For each group we measure the *missed rate*, the false alarm rate and precision, with 95% confidence intervals because the groups are small.

**7. Fairness mitigation.** We give each age group its own decision threshold, chosen on the training data so that each group's missed rate is as close to 10% as possible, and compare the results before and after.

**8. Interpretability and error analysis.** *Permutation importance* shuffles one measurement at a time and measures how much the model's score drops, which shows what the model relies on. This shows association, not cause. We also break down the model's mistakes by type and age group.

## Results

From the latest run of notebook 02. Cross-validation scores on the training file:

| Model | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| Gradient boosting (selected) | 0.942 | 0.921 | 0.924 |
| Random forest | 0.934 | 0.924 | 0.917 |
| K-nearest neighbors | 0.900 | 0.866 | 0.870 |
| Logistic regression | 0.852 | 0.793 | 0.803 |

- On the validation file, gradient boosting reaches 0.936 accuracy and 0.917 macro-F1, and catches 39 of 46 high-risk patients (85%).
- Blood sugar is by far the most important measurement, followed by systolic blood pressure. Body temperature and age matter much less. The engineered high blood sugar flag is never used, because the model already has the exact blood sugar value.

### Fairness: high-risk teens are missed most often

On the validation file, the model misses 25% of high-risk patients under 20, against about 13% in the older groups. The groups are small (8 to 23 high-risk patients each), so the confidence intervals overlap.

A more honest test makes the gap much clearer. In cross-validation where identical rows are kept in the same part, so the model is never tested on a copy of a row it trained on, the model misses **48% of high-risk teens (14 of 29) against about 15% for older patients**. The data explains why:

- Every high-risk teen has a fever (100°F or more), but only about half have high blood sugar or blood pressure. In patients 20 and older, about 90% of high-risk cases show high blood sugar or blood pressure, and adults make up most of the data, so the model learns the adult pattern.
- A quarter of teens who are *not* high risk also have a fever, so fever alone does not separate them.
- There are only 21 distinct high-risk teens in the whole dataset.

**Mitigation.** Per-group thresholds cut missed high-risk patients from 7 to 4 of 46, for a small accuracy cost (0.936 to 0.930). All three newly caught patients are 35+. The teen gap does not close: the missed teens get a predicted probability near 0, so no threshold catches them. We also tried giving high-risk teens more weight in training and adding fever features. Neither lowered the teen missed rate meaningfully. Closing the gap needs more data on teen pregnancies, and until then a model like this shouldn't be relied on to screen pregnant teenagers.

### Results with duplicates removed

These numbers come from an earlier version of notebook 02, before the engineered features and cross-validation were added. Keeping duplicates means many validation rows are exact copies of training rows (132 of 172), so the model is partly tested on patients it has already seen. To see how much that matters, we reran the same models with duplicates removed *before* the split. Everything else was unchanged: the same heart-rate filter, the same two classes, the same 80/20 split and the same model settings.

That leaves 428 records (323 `not high risk`, 105 `high risk`), split into 342 for training and 86 for validation. Only 9 validation rows still match a training row. These are patients whose measurements were identical but who were labelled `low risk` in one row and `mid risk` in the other, which became the same label once those classes were merged.

| Model | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| Random forest (selected) | 0.860 | 0.827 | 0.817 |
| K-nearest neighbors | 0.860 | 0.811 | 0.811 |
| Gradient boosting | 0.837 | 0.763 | 0.772 |
| Logistic regression | 0.837 | 0.731 | 0.754 |

Compared with the results above:

- **Every model scores lower.** The best macro-F1 drops from 0.910 to 0.817, and accuracy from 0.930 to 0.860.
- **The best model changes.** Random forest beats gradient boosting, which falls to third. Gradient boosting gained the most from seeing repeated rows.
- **Fewer high-risk patients are caught:** 76% (16 of 21), down from 85%.
- **The weakest age group changes.** Patients aged 10–19 now have the lowest accuracy (0.800), with 40+ at 0.833. With only 16–27 validation patients per age group, these gaps are too noisy to draw firm conclusions from.
- **The important measurements stay the same.** Blood sugar, systolic blood pressure and age are still the top three.

These numbers are a more realistic estimate of how the model would do on patients it has never seen.

### Limitations

- **The main results are probably too optimistic.** Because duplicate rows are kept, the models are partly tested on patients they have already seen. This affects the cross-validation scores too, because copies of a row can land in different parts.
- Merging `mid risk` into `not high risk` means the model can't tell mid-risk patients apart from low-risk ones.
- Age is the only fairness check possible with this data, and age is also one of the model's inputs.
- The model misses about half of high-risk teens on an honest test, and none of the mitigations we tried fixed this.

## Repository layout

```
data/
  12_maternal_health_risk_train.csv   original data, never modified
  train_clean.csv                     cleaned training set (made by step 3)
  val_clean.csv                       cleaned validation set (made by step 3)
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

1. Run `notebooks/01_eda_cleaning.ipynb` from top to bottom. It writes the two cleaned files to `data/`. It also works in Google Colab once the project folder is uploaded.
   - To make the cleaned files without opening a notebook, run `python src/clean.py` from the project folder instead. It produces the same files.
2. Run `notebooks/02_modeling_fairness_interpretability.ipynb` from top to bottom.

If you change the cleaning, change it in both notebook 01 and `src/clean.py`: notebook 01 has its own copy of the `clean()` function.
