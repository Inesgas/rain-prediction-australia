# Phase 1 - Foundations And Containerization

Deadline: June 5, 2026

Phase 1 establishes the first MLOps layer for the Australian rain prediction project. It turns the data science work into a reproducible baseline service with a trained model artifact, validation tests, an inference API, and Docker packaging.

## Objective

The objective is to serve a reproducible baseline model that predicts whether rainfall tomorrow will exceed 1 mm for an Australian weather station.

Target variable:

```text
rain_tomorrow
```

Positive class:

```text
Yes / Rain tomorrow
```

## Scope

| Requirement | Status | Location |
| --- | --- | --- |
| Project objectives and key metrics | Complete | `docs/mlops_phase1.md`, `models/phase1_baseline/metadata.json` |
| Reproducible development environment | Complete | `requirements.txt`, `setup.py` |
| Data collection and preprocessing inputs | Complete | `data/raw/weatherAUS.csv`, `data/processed/rain_model_dataset_aligned.csv` |
| Baseline model training and evaluation | Complete | `src/docker/training/training_script.py` |
| Unit tests | Complete | `tests/test_inference_service.py`, `tests/test_api_server.py` |
| Basic inference API | Complete | `src/docker/prediction/prediction_script.py`, `src/docker/prediction/prediction_api.py` |
| Basic containerization | Complete | `src/docker/prediction/prediction.Dockerfile`, `src/docker/docker-compose-dev.yml`, `.dockerignore` |

## Repository Structure

```text
.
|-- .dockerignore
|-- README.md
|-- requirements.txt
|-- setup.py
|
|-- data
|   |-- raw
|   |   `-- weatherAUS.csv
|   `-- processed
|       |-- rain_model_dataset_aligned.csv
|       `-- ines_selected_top25_features_aligned.txt
|
|-- docs
|   |-- mlops_phase1.md
|   `-- phase1_foundations_containerization.md
|
|-- models
|   |-- final_winner_package
|   `-- phase1_baseline
|       |-- logistic_baseline.joblib
|       |-- metadata.json
|       `-- sample_input.json
|
|-- src
|   |-- config
|   |   |-- __init__.py
|   |   `-- paths.py
|   |
|   |-- data_science
|   |   |-- features
|   |   |-- models
|   |   |-- streamlit
|   |   |-- validation_common
|   |   |-- visualization
|   |   `-- experiments
|   |
|   |-- docker
|   |   |-- docker-compose-dev.yml
|   |   |-- prediction
|   |   |   |-- prediction.Dockerfile
|   |   |   |-- prediction_api.py
|   |   |   `-- prediction_script.py
|   |   |-- testing
|   |   |   `-- testing_script.py
|   |   `-- training
|   |       `-- training_script.py
|   |
|   `-- script
|       `-- phase1_smoke_test.py
|
`-- tests
    |-- test_api_server.py
    `-- test_inference_service.py
```

## Model

Baseline model:

```text
Logistic Regression
```

Feature set:

```text
aligned_top25_shortlist
```

Training artifact:

```text
models/phase1_baseline/logistic_baseline.joblib
```

Metadata artifact:

```text
models/phase1_baseline/metadata.json
```

Sample prediction payload:

```text
models/phase1_baseline/sample_input.json
```

## Metrics

| Metric | Value |
| --- | ---: |
| ROC-AUC | 0.8620 |
| F1-score | 0.6298 |
| Accuracy | 0.8199 |
| Precision | 0.5820 |
| Recall | 0.6861 |
| Threshold | 0.58 |

Chronological split:

| Split | Rows | Dates |
| --- | ---: | --- |
| Train | 113754 | 2007-11-01 to 2015-11-10 |
| Test | 28439 | 2015-11-10 to 2017-06-25 |

The chronological split preserves the forecasting nature of the problem by keeping future observations out of the training window.

## Baseline Pipeline

The Phase 1 training pipeline starts from the aligned processed modeling dataset and applies:

- chronological sorting by date
- 80/20 chronological train-test split
- median imputation for numeric features
- standard scaling for numeric features
- constant imputation for categorical features
- one-hot encoding for categorical features
- balanced logistic regression
- threshold-based class prediction
- metric export to model metadata

## Data Inputs

| Input | Role |
| --- | --- |
| `data/raw/weatherAUS.csv` | Original weather dataset |
| `data/processed/rain_model_dataset_aligned.csv` | Processed modeling table |
| `data/processed/ines_selected_top25_features_aligned.txt` | Baseline feature contract |

Large raw and processed datasets remain local artifacts and are excluded from Git tracking.

## Inference API

The prediction service exposes a compact HTTP API.

| Method | Endpoint | Response |
| --- | --- | --- |
| GET | `/health` | Service status, API version, and loaded model name |
| GET | `/model-info` | Service name, API version, model metadata, metrics, threshold, and required features |
| POST | `/predict` | Service name, API version, predicted label, rain probability, no-rain probability, threshold, and feature count |

Example prediction response:

```json
{
  "service": "weather-phase1-inference-api",
  "api_version": "1.0.0",
  "model_name": "phase1_logistic_regression",
  "model_role": "phase1_baseline",
  "predicted_label": "No rain",
  "probability_rain": 0.5142254358110185,
  "probability_no_rain": 0.48577456418898146,
  "threshold": 0.58,
  "feature_count": 25
}
```

Example validation error:

```json
{
  "status": "error",
  "error": "invalid_payload",
  "message": "Payload is missing required features.",
  "missing_features": ["rain_today"]
}
```

## Containerization

The Phase 1 container structure packages the prediction API as a Docker service.

| File | Purpose |
| --- | --- |
| `src/docker/prediction/prediction.Dockerfile` | Prediction API image definition |
| `src/docker/docker-compose-dev.yml` | Local Compose service definition |
| `.dockerignore` | Docker build-context exclusions |

## Validation

The test suite validates:

- prediction response format
- missing-feature validation
- structured API error response
- model metadata contract
- API health behavior
- API prediction behavior

Latest local validation:

```text
5 passed
```

## Phase 1 Limits

- The API uses Python's standard library HTTP server.
- Docker packaging covers one prediction API container.
- Data and model versioning are reserved for Phase 2.
- MLflow tracking is reserved for Phase 2.
- CI/CD is reserved for Phase 3.
- Monitoring and drift detection are reserved for Phase 4.

## Phase 2 Direction

Phase 2 extends the foundation with:

- MLflow experiment tracking
- model and data versioning
- separated training and prediction services
- expanded Docker service definitions
- orchestration for the service workflow
