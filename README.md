# ELEG 405 — Building Energy Load Prediction

## Project

Effects of Model Complexity and Feature Availability on Building Energy-Load Prediction

Jacob Baker  
Nathan Castro

## Research Question

How do regression-model complexity and the amount of available architectural information affect the accuracy and computational efficiency of building heating- and cooling-load prediction?

## Models

- Linear Regression
- Ridge Regression
- Random Forest Regression

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Then activate it in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the project requirements:

```bash
python -m pip install -r requirements.txt
```

## Collaboration

Each person should work on their own branch to avoid interfering with the other's work.

**Jacob:** `jacob-work` — data preparation, EDA, shared evaluation tools, linear regression, and ridge regression.

**Nate:** `nate-work` — random forest, tuning, timing, and model-comparison experiments.

After cloning the repository, create your branch:

```bash
git switch -c nate-work
git push -u origin nate-work
```

Before starting a new session, pull the latest changes to `main` and merge them into your working branch:

```bash
git switch main
git pull
git switch nate-work
git merge main
```

If the branch already exists locally, use `git switch nate-work` instead of creating it again.

Keep `main` as the stable, working version. Merge completed work through GitHub pull requests, and avoid editing each other's notebooks without coordinating.

## Shared Experiment Setup

- Dataset: UCI Energy Efficiency (`data/raw/ENB2012_data.xlsx`)
- Split: 80% development / 20% held-out test, seed 42
- Cross-validation: shuffled 5-fold CV on development data, seed 42
- Targets: heating and cooling load, modeled separately
- Feature counts: 2, 4, 6, 8
- Feature selection: mutual information, ranked separately for each target, using `src/features.py`
- Feature selection must be fitted inside training folds, never on the complete development set before CV.
- Sensitivity check: linear regression is also run with forward selection, using `make_forward_selector` in `src/features.py`
- Linear regression: no scaling
- Ridge: `StandardScaler`, with alpha selected by inner 3-fold CV from `[0.01, 0.1, 1, 10, 100]`
- Random forest: no scaling; tuning handled in Nate's notebook
- Metrics: MAE, RMSE, R², training time, prediction time, feature-selection time, tuning time
- Timing: use `median_time` from `src/evaluation.py` (median of 20 runs); column definitions are at the top of that file
- Robustness: repeated CV with shuffle seeds 0–4, and design-grouped CV that keeps the orientation copies of each building design in the same fold (`get_group_cv` and `make_design_groups`)
- Do not use the held-out test set until the final model-selection decisions are complete.

Results are saved to `results/tables/`, with one row per target, model, feature count, and outer fold. Stochastic model runs also identify their random seed.

## Running the Experiments

With the virtual environment activated, run the notebooks in `notebooks/` in order:

1. `01_data_eda.ipynb` — data loading, checks, and exploratory analysis
2. `02_linear_ridge_jacob.ipynb` — linear and ridge feature ablation, forward-selection comparison
3. `03_random_forest_nate.ipynb` — random forest experiments
4. `04_robustness_jacob.ipynb` — repeated and design-grouped CV for linear and ridge (about 12 minutes)
5. `05_linear_diagnostics_jacob.ipynb` — linear failure analysis and ridge alpha sweep
6. `06_results_summary.ipynb` — combined tables and figures from the saved 
7. `07_random_forest_evaluation_nate.ipynb` — random forest robustness evaluation cross-model comparisons, computational performance, final held-out testing, and prediction error analysis

Notebook 06 only reads `results/tables/`, so re-run it after any model notebook updates its results. To include a new results file, add it to `RESULT_FILES` in that notebook.

To run a notebook without opening Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/05_linear_diagnostics_jacob.ipynb
```

Figures are saved to `results/figures/`. LaTeX versions of the summary tables are saved as `.tex` files in `results/tables/`.


## Checkpoint 2 — Experimental Results and Analysis

Checkpoint 2 expands the initial model comparisons with feature ablation, hyperparameter tuning, computational performance measurements, and error analysis. All experiments use the development set for cross-validation, while the held-out test set remains unused during model selection.

### Random Forest Experiments

The Random Forest experiments are implemented in `notebooks/03_random_forest_nate.ipynb`.

- **Baseline:** 100-tree Random Forest evaluated across five cross-validation folds and five random seeds.
- **Feature Ablation:** Compared 2, 4, 6, and 8 input features using fixed-order and mutual-information feature selection.
- **Hyperparameter Tuning:** Evaluated 12 configurations per target using different numbers of trees, maximum depths, and minimum leaf sizes.
- **Model Comparison:** Compared Random Forest with Linear Regression and Ridge Regression.
- **Computational Performance:** Recorded model training and prediction times.
- **Failure Analysis:** Examined prediction errors across heating- and cooling-load quartiles.

### Principal Results

Random Forest achieved the lowest cross-validation prediction errors among the three models.

| Model | Heating RMSE | Cooling RMSE |
|---|---:|---:|
| Linear Regression | 2.9158 | 3.2131 |
| Ridge Regression | 2.9157 | 3.2134 |
| Random Forest | 0.4903 | 1.6914 |

These values represent the lowest mean validation RMSE for each model across the tested feature counts. Random Forest performed best using six mutual-information-selected features.

Hyperparameter tuning selected 200-tree configurations, with validation RMSE values of 0.5152 for heating and 1.7106 for cooling using eight features and one fixed model seed.

Random Forest required more training time than the simpler regression models but achieved substantially lower prediction error.

### Checkpoint 2 Output Files

**Results Tables:** `results/tables/`

- `random_forest_mi_ablation_cv.csv`
- `random_forest_mi_ablation_summary.csv`
- `random_forest_tuning_cv.csv`
- `random_forest_tuning_summary.csv`
- `random_forest_best_configs.csv`
- `checkpoint2_model_comparison.csv`
- `checkpoint2_timing_comparison.csv`
- `checkpoint2_rf_error_by_range.csv`

**Results Figures:** `results/figures/`

- `checkpoint2_heating_load_comparison.png`
- `checkpoint2_cooling_load_comparison.png`
- `checkpoint2_heating_load_training_time.png`
- `checkpoint2_cooling_load_training_time.png`
- `checkpoint2_heating_load_error_analysis.png`
- `checkpoint2_cooling_load_error_analysis.png`

### Reproducing Checkpoint 2 Results

1. Install dependencies using `pip install -r requirements.txt`.
2. Run `notebooks/03_random_forest_nate.ipynb`.
3. Run `notebooks/06_results_summary.ipynb` to regenerate combined results.
4. Review the generated CSV files and figures in the `results/` directory.

Random Forest timing uses wall-clock measurements, while some Linear Regression and Ridge Regression timings use repeated measurements. Feature-selection and tuning costs should be considered separately.



## Checkpoint 3 — Model Evaluation and Final Results

Checkpoint 3 expands the previous experiments through model robustness evaluation, computational performance comparisons, final held-out testing, and prediction error analysis. Final model configurations were selected using development-set grouped cross-validation before evaluating the held-out test set.

### Random Forest Evaluation

The Random Forest evaluation and final model comparisons are implemented in `notebooks/07_random_forest_evaluation_nate.ipynb`.

- **Repeated Cross-Validation:** Completed 1,000 Random Forest evaluations across five cross-validation seeds, five model seeds, two targets, and four feature counts.
- **Design-Grouped Cross-Validation:** Completed an additional 1,000 evaluations while keeping related building designs separated between training and validation.
- **Model Comparison:** Combined Random Forest results with Jacob's Linear and Ridge Regression robustness results.
- **Computational Performance:** Compared all three models using consistent timing measurements with 20 repetitions and single-worker execution.
- **Final Test Evaluation:** Evaluated six finalized model configurations using 154 held-out observations.
- **Error Analysis:** Examined actual-versus-predicted results, residuals, and prediction errors across building heights.

### Model Robustness Results

The following values represent the lowest mean validation RMSE for each model using mutual-information feature selection.

| Model | Random CV Heating | Grouped CV Heating | Random CV Cooling | Grouped CV Cooling |
|---|---:|---:|---:|---:|
| Linear Regression | 2.9344 | 3.0154 | 3.2278 | 3.2770 |
| Ridge Regression | 2.9351 | 3.0145 | 3.2271 | 3.2786 |
| Random Forest | 0.5049 | 0.8544 | 1.6791 | 1.6980 |

Random Forest continued to outperform both linear models under grouped validation. Heating predictions were more sensitive to building design overlap, while cooling performance remained relatively consistent across both validation methods.

### Final Held-Out Test Results

All models were trained using the 614 development observations and evaluated using the 154 held-out test observations.

| Target | Model | Features | RMSE | MAE | R² |
|---|---|---:|---:|---:|---:|
| Heating | Linear Regression | 8 | 3.0254 | 2.1821 | 0.9122 |
| Heating | Ridge Regression | 8 | 3.0264 | 2.1829 | 0.9121 |
| Heating | Random Forest | 6 | 0.5035 | 0.3773 | 0.9976 |
| Cooling | Linear Regression | 6 | 3.1550 | 2.2012 | 0.8926 |
| Cooling | Ridge Regression | 6 | 3.1554 | 2.2006 | 0.8925 |
| Cooling | Random Forest | 8 | 1.7530 | 1.0839 | 0.9668 |

Random Forest reduced held-out test RMSE by approximately 83.4% for heating and 44.4% for cooling compared with Linear Regression.

Six features provided the best Random Forest heating performance, while eight features provided the best cooling performance under grouped validation.

### Computational Performance

All three models were evaluated using consistent timing measurements. The following results use all eight architectural features, with execution times reported in milliseconds.

| Target | Model | Training Time | Prediction Time | Total Fit Time |
|---|---|---:|---:|---:|
| Heating | Linear Regression | 2.314 | 1.114 | 2.314 |
| Heating | Ridge Regression | 4.988 | 1.607 | 127.178 |
| Heating | Random Forest | 238.373 | 12.820 | 238.373 |
| Cooling | Linear Regression | 2.023 | 0.825 | 2.023 |
| Cooling | Ridge Regression | 3.866 | 1.090 | 121.869 |
| Cooling | Random Forest | 183.770 | 8.438 | 183.770 |

Random Forest required more computational time but maintained practical training and prediction times for this dataset. Ridge hyperparameter tuning introduced additional computational costs without significantly improving prediction accuracy.

Timing includes Ridge hyperparameter selection but excludes previous Random Forest tuning. Total fit time is estimated using component timing measurements. Prediction times represent an entire validation batch.

### Limitations and Potential Improvements

- Related building configurations may make random validation results optimistic.
- The held-out test set uses a random row-level split rather than a design-grouped split.
- Random Forest produced larger cooling prediction errors for taller buildings, with RMSE increasing from approximately 0.27 for 3.5-meter buildings to 2.39 for 7-meter buildings.
- The dataset contains only 768 simulated building configurations.
- Future work could include grouped hyperparameter tuning, additional nonlinear models, computational optimization, independent design-grouped testing, and evaluation using real-world building data.

### Checkpoint 3 Output Files

**Results Tables:** `results/tables/`

- `random_forest_repeated_cv.csv`
- `random_forest_grouped_cv.csv`
- `random_forest_grouped_cv_summary.csv`
- `random_forest_robustness_comparison.csv`
- `checkpoint3_all_model_robustness.csv`
- `checkpoint3_best_model_comparison.csv`
- `checkpoint3_model_timing.csv`
- `checkpoint3_model_timing_summary.csv`
- `checkpoint3_final_configurations.csv`
- `checkpoint3_final_test_results.csv`
- `checkpoint3_final_test_predictions.csv`
- `checkpoint3_validation_test_comparison.csv`
- `checkpoint3_errors_by_height.csv`
- `checkpoint3_rf_error_summary.csv`

**Results Figures:** `results/figures/`

- `random_forest_robustness_comparison.png`
- `checkpoint3_all_model_robustness.png`
- `checkpoint3_computational_performance.png`
- `checkpoint3_final_test_performance.png`
- `checkpoint3_actual_vs_predicted.png`
- `checkpoint3_errors_by_height.png`
- `checkpoint3_rf_residuals.png`

All 14 result tables and 7 visualizations were successfully generated and verified.

### Reproducing Checkpoint 3 Results

1. Install dependencies using `pip install -r requirements.txt`.
2. Run the previous experiment notebooks if their saved results are unavailable.
3. Run `notebooks/04_robustness_jacob.ipynb` to generate Linear and Ridge robustness results if needed.
4. Run `notebooks/07_random_forest_evaluation_nate.ipynb`.
5. Review the generated CSV files and figures in the `results/` directory.
6. Confirm that all 21 expected output files pass the notebook's final verification check.

### Overall Findings

Random Forest achieved the strongest prediction accuracy across both heating and cooling targets while maintaining practical computational costs for this dataset. The results demonstrate that model complexity and feature availability influence building energy-load prediction, with nonlinear modeling providing substantial accuracy improvements over Linear and Ridge Regression.

### Remaining Work

- Verify reproducibility from a clean environment.
- Complete the final recorded presentation.
- Complete the final IEEE project report.
