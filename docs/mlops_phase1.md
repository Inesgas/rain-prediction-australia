# MLOps Phase 1

Deadline: June 5, 2026

Phase 1 turns the Australian rain prediction project into a reproducible baseline service. The model predicts whether rainfall tomorrow will exceed 1 mm for a weather station.

## Objective

- Business objective: produce a next-day rain/no-rain prediction that can be served through an API and monitored later.
- Target: `rain_tomorrow`, mapped from `Yes`/`No` to binary classification.
- Baseline model: logistic regression on the aligned top-25 feature set.
- Primary metrics: ROC-AUC and F1-score.
- Supporting metrics: accuracy, precision, recall, threshold, and chronological train/test dates.

## Baseline Results

| Metric | Value |
| --- | ---: |
| ROC-AUC | 0.8620 |
| F1-score | 0.6298 |
| Accuracy | 0.8199 |
| Precision | 0.5820 |
| Recall | 0.6861 |
| Threshold | 0.58 |

## Data Inputs

| Input | Role |
| --- | --- |
| `data/raw/weatherAUS.csv` | Original weather dataset |
| `data/processed/rain_model_dataset_aligned.csv` | Processed modeling table |
| `data/processed/ines_selected_top25_features_aligned.txt` | Baseline feature contract |

Large raw and processed datasets remain local artifacts and are excluded from Git tracking.

## Model Artifacts

```text
models/phase1_baseline/logistic_baseline.joblib
models/phase1_baseline/metadata.json
models/phase1_baseline/sample_input.json
```

The metadata file stores the model name, feature contract, categorical and numeric feature split, threshold, metrics, row counts, and chronological train/test date ranges.

## Source Structure

| Path | Purpose |
| --- | --- |
| `src/config/paths.py` | Shared path configuration |
| `src/docker/training/training_script.py` | Baseline model training entry point |
| `src/docker/prediction/prediction_script.py` | Model loading and prediction logic |
| `src/docker/prediction/prediction_api.py` | HTTP inference API |
| `src/docker/testing/testing_script.py` | Test entry point |
| `src/docker/prediction/prediction.Dockerfile` | Prediction API container |
| `src/docker/docker-compose-dev.yml` | Local Compose service definition |
| `tests/` | Inference and API tests |

## Inference API

| Method | Endpoint | Response |
| --- | --- | --- |
| GET | `/health` | Service status, API version, and loaded model name |
| GET | `/model-info` | Service name, API version, model metadata, metrics, threshold, and required features |
| POST | `/predict` | Service name, API version, predicted label, rain probability, no-rain probability, threshold, and feature count |

API errors use the same JSON shape across endpoints:

```json
{
  "status": "error",
  "error": "invalid_payload",
  "message": "Payload is missing required features.",
  "missing_features": ["rain_today"]
}
```

## Validation

Latest local test result:

```text
5 passed
```

The validation suite covers the inference contract, missing-feature handling, structured API errors, metadata output, API health response, and API prediction response.

## Containerization

Phase 1 includes a Docker image definition for the prediction API and a Compose file for local service execution.
