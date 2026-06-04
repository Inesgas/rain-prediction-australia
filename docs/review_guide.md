# Weather Prediction Project Files

This repository contains the final notebooks, Word report, Streamlit app, figures, and model evidence.

## Notebook Sequence

1. `notebooks/01_data_audit.ipynb`
2. `notebooks/02_preprocessing_and_feature_engineering.ipynb`
3. `notebooks/03_exploratory_modeling.ipynb`
4. `notebooks/04_model_ranking_and_final_selection.ipynb`
5. `notebooks/05_model_refinement.ipynb`
6. `notebooks/06_final_model_summary.ipynb`

Word report:

```text
reports/project_docs/Weather Forecast in Australia_Final_Report_IG_OR_expert_revised.docx
```

The XGBoost pruning and dense-network evidence is integrated into Notebook 3.

## Streamlit App

The app source is located at `src/data_science/streamlit/app.py`.

The app uses saved files in `models/final_winner_package`, `reports/figures`, and `data/processed/locations_metadata.csv`.

## Repository Contents

- Final notebooks
- Word report
- Streamlit app source
- Saved model evidence and Streamlit model bundles
- Final figures
- Minimal processed metadata needed by the app
- Project requirements and setup files
