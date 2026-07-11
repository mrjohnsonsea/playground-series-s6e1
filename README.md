# Predicting Student Test Scores

A supervised regression project for the Kaggle **[Playground Series — Season 6, Episode 1](https://www.kaggle.com/competitions/playground-series-s6e1/)** competition. The goal is to predict students' exam scores (0–100) from behavioral, demographic, and environmental features. The project takes the full workflow from raw data to a submission file: exploratory analysis, a model bake-off, cross-validation, and hyperparameter tuning with Optuna.

**Best model:** tuned XGBoost — **5-fold CV RMSE ≈ 8.76** (R² ≈ 0.79).

---

## Problem

Given ~630K student records, predict `exam_score`, a continuous target ranging from 0 to 100. Model quality is measured by **root mean squared error (RMSE)** on held-out data.

## Dataset

| Split | Rows | Columns |
|-------|------|---------|
| Train | 630,000 | 11 features + `exam_score` |
| Test  | 270,000 | 11 features |

- **Target:** `exam_score` (continuous, 0–100).
- **Numerical features:** `age`, `study_hours`, `class_attendance`, `sleep_hours`.
- **Categorical features:** `gender`, `course`, `internet_access`, `sleep_quality`, `study_method`, `facility_rating`, `exam_difficulty`.
- **No missing values** in either split.

> The competition CSVs are not committed to this repository. Download them from the [competition data page](https://www.kaggle.com/competitions/playground-series-s6e1/data) and place `train.csv`, `test.csv`, and `sample_submission.csv` in `data/playground-series-s6e1/`. The notebook writes its predictions to `data/submission/submission.csv`.

## Approach

1. **Structural inspection** — shapes, dtypes, and summary statistics for train and test; confirmed the train/test distributions match and there are no missing values.
2. **Train/dev split** — an 80/20 split (`random_state=206`) creates a held-out dev set. EDA is performed only on the training portion to avoid leaking information from the dev set.
3. **Exploratory data analysis** — target distribution, correlation analysis, and per-category box/KDE/scatter plots to identify signal (see [Key findings](#key-findings)).
4. **Preprocessing** — a scikit-learn `ColumnTransformer` one-hot encodes the categorical features (`handle_unknown='ignore'`) and passes the numerical features through unchanged. Wrapped in a `Pipeline` so every model shares identical preprocessing and there is no leakage across folds.
5. **Model bake-off** — a mean-predicting `DummyRegressor` baseline plus Linear Regression, Random Forest, LightGBM, and XGBoost, each scored on the dev set (RMSE / R² / MAE) with residual diagnostics.
6. **Cross-validation** — the top model re-validated with 5-fold CV to confirm the dev-set result is stable.
7. **Hyperparameter tuning** — a 20-trial Optuna TPE search over XGBoost's depth, learning rate, subsampling, and regularization parameters, optimizing 5-fold CV RMSE.
8. **Prediction** — the tuned model refits and generates `data/submission/submission.csv`.

## Results

**Model bake-off** (dev-set holdout, 126K rows):

| Model | RMSE | R² | MAE |
|-------|-----:|---:|----:|
| **XGBoost** | **8.75** | **0.786** | **6.98** |
| LightGBM | 8.77 | 0.785 | 7.00 |
| Linear Regression | 8.88 | 0.779 | 7.09 |
| Random Forest | 9.08 | 0.769 | 7.23 |
| Dummy (mean) | 18.91 | 0.000 | 15.54 |

- **XGBoost** was selected and confirmed with **5-fold CV: RMSE 8.778 ± 0.027**, R² 0.785 ± 0.001 — a tight spread, so the model generalizes consistently.
- **Optuna tuning gave a marginal gain** — CV RMSE improved from 8.778 to **8.759** over 20 trials. The default gradient-boosting configuration was already near the ceiling for this feature set.
- **Linear Regression lands within ~1.5% of the tuned model**, which tells its own story: most of the signal is roughly linear in `study_hours`, and the gradient-boosted trees mainly recover the categorical ceiling/floor effects on top of it.

## Key findings

The EDA drove the modeling decisions:

- **The target is multimodal, not normal** — three modes: a low bump (~20), a broad main mode (~60), and a sharp ceiling spike at 100. These are driven by categorical subgroups rather than any single continuous variable, which is why tree-based models fit the data well.
- **`study_hours` is the dominant predictor** (r = 0.76), followed by `class_attendance` (r = 0.36). `sleep_hours` is weak (r = 0.17) and `age` is essentially noise (r = 0.01).
- **`study_method` drives the ceiling spike** — "coaching" produces a large density spike at a score of 100.
- **`sleep_quality` and `facility_rating` separate cleanly** — scatterplots of `study_hours` vs. `exam_score`, colored by each, show distinct clusters (good vs. poor, high vs. low).
- **No meaningful signal** from `gender`, `course`, `internet_access`, or `exam_difficulty`.

## Reproduce

This project uses [uv](https://docs.astral.sh/uv/) for dependency management (Python 3.14).

```bash
# Install dependencies into a local .venv
uv sync

# Launch Jupyter and run the notebook end to end
uv run jupyter lab notebooks/01_predicting_student_test_scores.ipynb
```

Running the notebook top to bottom reproduces the EDA, the model comparison, the Optuna search, and writes `data/submission/submission.csv`.

> `main.py` is project scaffolding only — the analysis lives entirely in the notebook.

## Project structure

```
.
├── notebooks/
│   └── 01_predicting_student_test_scores.ipynb   # Full analysis (the deliverable)
├── data/                                          # Gitignored — download CSVs from Kaggle
│   ├── playground-series-s6e1/                    # Competition train/test/sample CSVs
│   └── submission/submission.csv                  # Generated predictions
├── main.py                                        # Scaffolding
├── pyproject.toml                                 # Dependencies (uv)
└── uv.lock
```

## Tech stack

- **Language:** Python 3.14
- **Data & compute:** pandas, NumPy
- **Modeling:** scikit-learn, XGBoost, LightGBM
- **Tuning:** Optuna (TPE sampler)
- **Visualization:** Matplotlib, seaborn
- **Environment:** uv

---

*Author: Mike Johnson*
