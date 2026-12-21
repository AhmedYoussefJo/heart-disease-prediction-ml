# Heart Disease Prediction

Predicting heart disease from clinical measurements with scikit-learn — built as my DEPI machine learning project, then cleaned into a reproducible notebook.

The interesting part of this project is not the model. It is the data: **18.7% of the cholesterol values are missing values disguised as zeros**, and how they are handled matters more than which classifier is chosen.

> ⚠️ Learning project on a small public dataset. **Not for clinical use.**

## Problem

Binary classification: given age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate, exercise-induced angina, Oldpeak and ST slope, predict `HeartDisease` (0/1).

Recall is treated as the primary metric alongside ROC AUC, because a false negative — missing a patient who has heart disease — is worse than a false alarm. Accuracy alone would hide that.

## Data

`data/heart.csv` — 918 patients, 12 columns, no empty cells, 508 positive / 410 negative.

| Issue found | Rows | Handling |
|---|---|---|
| `Cholesterol = 0` (impossible) | 172 (18.7%) | → `NaN`, missingness flag, grouped median imputation after the split |
| `RestingBP = 0` (impossible) | 1 | Row dropped → 917 patients |

The cholesterol zeros are **not missing at random**: 88% of those patients have heart disease, versus 48% of everyone else. Deleting them would remove a fifth of the data and bias what remains.

## Leakage-safe preprocessing

1. Stratified 80/20 split first (`random_state=100`): 733 train / 184 test.
2. Cholesterol medians are computed **on the training set only**, grouped by age band × sex (cholesterol varies with both), then applied to the test set. A global training median is the fallback for an unseen group.
3. `Cholesterol_missing` flag kept, because missingness itself carries information — with the caveat below.
4. Numeric: median imputation + `StandardScaler`. Categorical: most-frequent imputation + `OneHotEncoder(handle_unknown='ignore')`. Both live in a `ColumnTransformer` inside a `Pipeline`, so nothing is fitted on test data.

## Models

- **Logistic Regression** (`max_iter=1000`) — simple, explainable baseline.
- **Random Forest** (200 trees) — captures non-linear effects without feature engineering.
- **Small TensorFlow neural network** (32 → 16 → 1) — kept as an optional notebook section. On 733 tabular training rows it gave no advantage over the simpler models in the original project, which is the expected result. It is not in the table below because the table only reports models executed in the cleaned run.

## Results

All numbers below come from running `heart_disease_prediction.ipynb` top to bottom.

**Held-out test set (184 patients, default 0.5 threshold)**

| Model | Accuracy | Recall | Precision | ROC AUC | False negatives |
|---|---|---|---|---|---|
| Logistic Regression | 0.832 | 0.833 | 0.859 | 0.902 | 17 / 102 |
| Random Forest | 0.870 | 0.882 | 0.882 | 0.919 | 12 / 102 |

**5-fold stratified cross-validation (training data only, mean ± std)**

| Model | Accuracy | Recall | Precision | ROC AUC |
|---|---|---|---|---|
| Logistic Regression | 0.875 ± 0.027 | 0.904 ± 0.044 | 0.874 ± 0.025 | 0.934 ± 0.015 |
| Random Forest | 0.869 ± 0.023 | 0.909 ± 0.038 | 0.862 ± 0.021 | 0.932 ± 0.016 |

**Reading this honestly:** in cross-validation the two models are essentially tied — logistic regression is even marginally ahead on AUC. The Random Forest's better test score comes from one 184-patient split, where a handful of patients move the number, so it is not proof that the forest is the better model. With this little data, the simpler explainable model is a defensible choice.

Top Random Forest features were `ST_Slope`, `MaxHR`, `Oldpeak` and asymptomatic chest pain — clinically plausible, though impurity importance is a rough guide, not a causal explanation.

## Limitations

- **Small, merged public dataset** (918 patients). No external validation, no information about how patients were selected, and results will not transfer to another hospital or population.
- **`Cholesterol_missing` may be a dataset artefact.** Missingness this strongly associated with the target (88% vs 48%) probably reflects which source dataset a record came from, not medicine. The model may partly be learning provenance. Testing performance without the flag is the first improvement I would make.
- **Cross-validation is very slightly optimistic:** the grouped cholesterol medians were calculated once on the whole training set before CV, rather than inside each fold. The clean fix is a custom transformer inside the pipeline.
- **Default 0.5 threshold.** At that threshold roughly 1 in 7–8 patients with heart disease is missed. A real screening tool would choose the threshold deliberately from the precision/recall trade-off, and would need calibration.
- No hyperparameter tuning, no probability calibration, no fairness check across sex or age groups, and no confidence intervals beyond the CV standard deviation.
- **Not for clinical use.**

## Next steps

1. Ablation: performance with vs without `Cholesterol_missing`.
2. Grouped imputation as a proper pipeline transformer, so CV is fully clean.
3. Threshold selection for a target recall, plus calibration curves.
4. Gradient boosting as a third model, tuned inside CV.
5. Error analysis: who are the false negatives?

## How to run

```bash
git clone https://github.com/AhmedYoussefJo/heart-disease-prediction-ml.git
cd heart-disease-prediction-ml
pip install -r requirements.txt
jupyter notebook heart_disease_prediction.ipynb
```

Run all cells. TensorFlow is optional — without it, the neural-network section prints a message and is skipped.

## Structure

```
heart-disease-prediction-ml/
├── heart_disease_prediction.ipynb   # EDA, preprocessing, models, evaluation (executed)
├── data/heart.csv
├── requirements.txt
└── README.md
```

## Author

**Ahmed Yousef Bakry** — Data Analyst | Python · SQL · Power BI · Machine Learning
[GitHub](https://github.com/AhmedYoussefJo) · [Portfolio](https://ahmedyousef-ml.vercel.app/)

This repository is a cleaned, reproducible version of my original DEPI notebook (`Models_Testing.ipynb`): same analysis and modelling logic, with a syntax error in the neural-network cell fixed, seeds set, and duplicated checks removed.
