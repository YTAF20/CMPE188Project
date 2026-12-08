# Maternal Health Risk Prediction (CMPE 188)

This project trains machine learning models to flag pregnant patients who are at **high risk** of complications, using six routine health measurements. It also checks whether the model works equally well for patients of different ages, and which measurements drive its predictions.

It is a class project. The model is not a medical tool and should not be used to make real clinical decisions.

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

**4. Compare models** (`notebooks/02_modeling_fairness_interpretability.ipynb`). We train four common classifiers (logistic regression, random forest, k-nearest neighbors and gradient boosting) and score them on the validation file. Because only about a quarter of patients are high risk, plain accuracy can look good even when the model misses high-risk patients. So we also report *balanced accuracy* and *macro-F1*, which weight both classes equally. The best model by macro-F1 is selected.

**5. Fairness check.** The data has no race, income or location columns, so the only group we can compare is age. We measure the selected model's accuracy for ages 10–19, 20–29, 30–39 and 40+.

**6. Interpretability.** The random forest's *feature importance* shows which measurements the model relies on most. This shows association, not cause.

## Results

From the latest run of notebook 02:

| Model | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| Gradient boosting (selected) | 0.930 | 0.904 | 0.910 |
| Random forest | 0.913 | 0.885 | 0.888 |
| K-nearest neighbors | 0.860 | 0.787 | 0.808 |
| Logistic regression | 0.860 | 0.774 | 0.801 |

- The selected model catches 85% of high-risk patients in the validation set (39 of 46).
- It is least accurate for patients aged 40+ (0.825, against 0.95–0.97 for the younger groups).
- Blood sugar is by far the most important measurement, followed by systolic blood pressure and age.

### Results with duplicates removed

Keeping duplicates means many validation rows are exact copies of training rows (132 of 172), so the model is partly tested on patients it has already seen. To see how much that matters, we reran the same models with duplicates removed *before* the split. Everything else was unchanged: the same heart-rate filter, the same two classes, the same 80/20 split and the same model settings.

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

- **The main results are likely too optimistic.** Because duplicate rows are kept, the models are partly tested on patients they have already seen. See the section above for results without duplicates.
- Merging `mid risk` into `not high risk` means the model can't tell mid-risk patients apart from low-risk ones.
- Age is the only fairness check possible with this data, and age is also one of the model's inputs.

## Repository layout

```
data/
  12_maternal_health_risk_train.csv   original data, never modified
  train_clean.csv                     cleaned training set (made by step 3)
  val_clean.csv                       cleaned validation set (made by step 3)
notebooks/
  01_eda_cleaning.ipynb               cleaning, charts, train/validation split
  02_modeling_fairness_interpretability.ipynb   models, fairness check, feature importance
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
