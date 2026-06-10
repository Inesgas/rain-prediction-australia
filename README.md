# Rain Prediction in Australia

Machine learning project for predicting rainfall in Australia using historical weather data.

This project follows the full data science workflow from raw weather records to a final, defensible rainfall prediction model. The main question is simple: given today's station-level weather observations, can we predict whether rainfall tomorrow will exceed 1 mm?

The final workflow keeps two retained models:

- **Logistic Regression** as the interpretable baseline.
- **Final hybrid CatBoost** as the selected predictive model.

The selected CatBoost workflow reaches **ROC-AUC 0.9016**, **F1 0.6853**, **precision 0.6302**, and **recall 0.7510** on the locked holdout comparison. Calibration and robustness checks are included so the project does not stop at one leaderboard score.

## Notebook Sequence

The final analysis is organized as:

1. `notebooks/01_data_audit.ipynb`
2. `notebooks/02_preprocessing_and_feature_engineering.ipynb`
3. `notebooks/03_exploratory_modeling.ipynb`
4. `notebooks/04_model_ranking_and_final_selection.ipynb`
5. `notebooks/05_model_refinement.ipynb`
6. `notebooks/06_final_model_summary.ipynb`

The pruning and dense-network evidence is already included in Notebook 3, so the project story stays compact.

## Final Outputs

- Final report: `reports/project_docs/Weather Forecast in Australia_Final_Report_IG_OR_FIGURE_NUMBERED_TOC_PAGE_NUMBERS.docx`
- Final report PDF: `reports/project_docs/Weather Forecast in Australia_Final_Report_IG_OR_FINAL_TOC_PAGE_NUMBERS.pdf`
- Review guide: `docs/review_guide.md`
- Final figures: `reports/figures/`
- Retained model evidence: `models/final_winner_package/`
- Streamlit app: `src/data_science/streamlit/app.py`

## MLOps Phase 1

The Phase 1 MLOps structure adds a reproducible logistic-regression baseline,
unit tests, a lightweight HTTP inference API, and Docker packaging.

API endpoints:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Service status, API version, and loaded model name |
| GET | `/model-info` | Model metadata, metrics, threshold, and required features |
| POST | `/predict` | Rain/no-rain prediction with class probabilities |

Phase 1 documentation:

- `docs/mlops_phase1.md`
- `docs/phase1_foundations_containerization.md`

## Data

The raw Kaggle/Bureau of Meteorology weather file is expected at:

```text
data/raw/weatherAUS.csv
```

Large raw and processed CSV datasets are stored with Git LFS. The data inventory is documented in `data/README.md` and `data/data_manifest.csv`.

The climate-grid reference files in `data/external/` are tracked directly in Git because the feature pipeline uses them for location and climate-zone enrichment. Small processed metadata files are also tracked directly in Git.

## Project Organization

```text
.
|-- LICENSE
|-- README.md
|-- requirements.txt
|-- setup.py
|
|-- docs
|   `-- review_guide.md  <- Short guide for reviewing the final package.
|
|-- data
|   |-- external          <- Tracked climate and station reference files.
|   |-- raw               <- Local raw weather archive, not tracked.
|   `-- processed         <- Local modeling tables ignored, except locations_metadata.csv.
|
|-- notebooks
|   |-- 01_data_audit.ipynb
|   |-- 02_preprocessing_and_feature_engineering.ipynb
|   |-- 03_exploratory_modeling.ipynb
|   |-- 04_model_ranking_and_final_selection.ipynb
|   |-- 05_model_refinement.ipynb
|   `-- 06_final_model_summary.ipynb
|
|-- src
|   |-- config                      <- Shared project and Phase 1 path configuration.
|   |-- docker                      <- MLOps service entry points and Docker files.
|   |   |-- prediction               <- Basic inference API and prediction logic.
|   |   |-- testing                  <- Service-style test runner.
|   |   `-- training                 <- Phase 1 baseline training script.
|   |-- script                      <- Local workflow and smoke-test helpers.
|   `-- data_science
|       |-- features                 <- Feature engineering and weather enrichment helpers.
|       |-- models                   <- Shared modeling utilities and legacy runner entry points.
|       |-- streamlit                <- Streamlit app and Model Studio bundle builder.
|       |-- visualization            <- Plotting helpers.
|       |-- validation_common        <- Shared split, evaluation, and hybrid pipeline helpers.
|       `-- experiments
|           |-- final_hybrid_refinement
|           |-- winner_model_calibration
|           |-- rolling_robustness_validation
|           |-- missingness_aware_hybrid_model
|           |-- hybrid_imputation_breakthrough
|           |-- geo_climate_context_extension
|           `-- *_benchmark          <- SVM, dense, sequence, CNN, attention, and clustering benchmarks.
|
|-- models
|   |-- final_winner_package
|   |   |-- final_hybrid_refinement_summary.json
|   |   |-- final_model_comparison.csv
|   |   |-- winner_calibration_summary.json
|   |   |-- robustness_summary.json
|   |   |-- final_model_summary.md
|   |   `-- streamlit_model_bundles
|   |       |-- final_hybrid_baseline_raw.pkl
|   |       |-- baseline_retuned_climate_isotonic.pkl
|   |       |-- lstm_context_14_regularized.pkl
|   |       |-- gru_context_21_deep.pkl
|   |       `-- manifest.json
|   |-- missingness_aware_hybrid_model
|   `-- winner_model_calibration
|
|-- reports
|   |-- figures
|   |   |-- fig_*.png              <- Exported audit, modeling, calibration, and robustness figures.
|   |   |-- fig_olesia             <- Integrated figures from Olesia's branch.
|   |   `-- integrated_evidence    <- Integrated pruning, calibration, and XGBoost evidence figures.
|   `-- project_docs
|       |-- Weather Forecast in Australia_Final_Report_IG_OR_FIGURE_NUMBERED_TOC_PAGE_NUMBERS.docx
|       `-- Weather Forecast in Australia_Final_Report_IG_OR_FINAL_TOC_PAGE_NUMBERS.pdf
|
`-- references            <- Scientific and climate reference material.
```

## Local-Only Files

Duplicate review package folders, generated zip files, Streamlit logs, local virtual environment, and large raw/processed datasets are ignored by Git.

## Method Summary

The project uses chronological evaluation rather than random splitting to avoid forecasting leakage. It audits missingness, station imbalance, seasonality, climate-zone behavior, feature relevance, threshold choice, calibration quality, and segment-level robustness.

The broad model search includes linear baselines, KNN, SVM, decision trees, random forests, XGBoost, CatBoost, LightGBM, dense neural networks, LSTM, GRU, attention, CNN, AutoML, and clustering/context variants. The final ranking keeps the best representative evidence while making clear which models were directly comparable and which depended on different preprocessing and feature-engineering surfaces.
