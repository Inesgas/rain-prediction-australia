# Phase 1 - Foundations And Containerization

Deadline: June 5, 2026

This document explains exactly what Phase 1 contains, how to run it, and how it connects the existing weather data science project to the first MLOps foundation. It follows the same practical documentation style as the reference MLOps repository `DataScientest-Studio/dec23_mlops_accidents`: clear repository tree, setup steps, model training steps, API usage, tests, Docker commands, and next structural steps.

## Phase 1 Goal

The goal of Phase 1 is to move from a notebook-centered data science project to a reproducible baseline service.

The use case stays the same:

> Predict whether it will rain tomorrow in Australia using today's station-level weather observations.

Target variable:

```text
rain_tomorrow
```

Positive class:

```text
Yes / Rain tomorrow
```

## Phase 1 Checklist

| Requirement | Status | Where |
| --- | --- | --- |
| Define project objectives and key metrics | Done | This document and `docs/mlops_phase1.md` |
| Set up a reproducible development environment | Done | `requirements.txt`, `setup.py`, setup commands below |
| Collect and preprocess data | Done from data science project | `data/raw/weatherAUS.csv`, `data/processed/rain_model_dataset_aligned.csv` |
| Build and evaluate a baseline ML model | Done | `src/docker/training/training_script.py` |
| Implement unit tests | Done | `tests/test_inference_service.py`, `tests/test_api_server.py` |
| Implement a basic inference API | Done | `src/docker/prediction/prediction_script.py`, `src/docker/prediction/prediction_api.py` |
| Add basic containerization | Done | `src/docker/prediction/prediction.Dockerfile`, `src/docker/docker-compose-dev.yml`, `.dockerignore` |

## Current Phase 1 Repository Tree

The reference MLOps project keeps model artifacts under `models/`, configuration in `src/config`, service code under `src/docker`, and utility scripts under `src/script`. Our Phase 1 now follows that shape with a training service, prediction service, testing helper, Docker Compose file, and local script folder.

```text
.
|-- .dockerignore                      <- Keeps local data, reports, logs, and venv out of Docker context.
|-- README.md                          <- Main project README with data science and MLOps entry points.
|-- requirements.txt                   <- Python dependencies, including pytest for Phase 1 tests.
|-- setup.py                           <- Editable package install support.
|
|-- data
|   |-- raw
|   |   `-- weatherAUS.csv             <- Original local dataset, ignored by Git.
|   `-- processed
|       |-- rain_model_dataset_aligned.csv
|       |                                      <- Processed modeling table used by Phase 1 training.
|       `-- ines_selected_top25_features_aligned.txt
|                                              <- Baseline feature contract.
|
|-- docs
|   |-- mlops_phase1.md                <- Short Phase 1 handoff.
|   `-- phase1_foundations_containerization.md
|                                          <- Detailed Phase 1 runbook.
|
|-- models
|   |-- final_winner_package           <- Existing data science final model evidence.
|   `-- phase1_baseline
|       |-- logistic_baseline.joblib    <- Serialized Phase 1 logistic regression pipeline.
|       |-- metadata.json               <- Metrics, feature contract, dates, threshold.
|       `-- sample_input.json           <- Valid payload for API tests and demos.
|
|-- src
|   |-- config
|   |   |-- __init__.py                 <- Re-exports project paths for old imports.
|   |   `-- paths.py                    <- Shared data, model, and Phase 1 paths.
|   |
|   |-- data_science
|   |   |-- features                    <- Data science feature engineering code.
|   |   |-- models                      <- Data science model utilities.
|   |   |-- streamlit                   <- Data science presentation app.
|   |   |-- validation_common           <- Shared research validation helpers.
|   |   |-- visualization               <- Report and presentation chart helpers.
|   |   `-- experiments                <- Historical modeling experiments and benchmarks.
|   |
|   |-- docker
|   |   |-- docker-compose-dev.yml      <- Dev compose file for the prediction service.
|   |   |
|   |   |-- prediction
|   |   |   |-- prediction.Dockerfile    <- Builds the prediction API container.
|   |   |   |-- prediction_api.py        <- Lightweight HTTP API.
|   |   |   `-- prediction_script.py     <- Loads model artifact and predicts.
|   |   |
|   |   |-- testing
|   |   |   `-- testing_script.py        <- Runs pytest in a service-like entrypoint.
|   |   |
|   |   `-- training
|   |       `-- training_script.py       <- Trains and saves the Phase 1 baseline model.
|   |
|   `-- script
|       `-- phase1_smoke_test.py        <- Calls /health, /model-info, and /predict.
|
`-- tests
    |-- test_api_server.py              <- API health and prediction tests.
    `-- test_inference_service.py       <- Inference service contract tests.
```

## Reference Repo Mapping

The reference repository uses a fuller microservice-oriented structure with folders such as:

```text
src/docker/training
src/docker/prediction
src/docker/testing
src/docker/frontend
src/docker/gateway
src/docker/docker-compose-dev.yml
```

Our Phase 1 equivalent is intentionally smaller:

| Reference pattern | Our Phase 1 equivalent | Why |
| --- | --- | --- |
| `src/docker/training` | `src/docker/training/training_script.py` | Phase 1 training service entrypoint. |
| `src/docker/prediction` | `src/docker/prediction/prediction_script.py`, `src/docker/prediction/prediction_api.py` | Phase 1 prediction service. |
| `src/docker/testing` | `src/docker/testing/testing_script.py`, `tests/` | Test service entrypoint plus pytest tests. |
| `models/` | `models/phase1_baseline/` | Stores the serialized baseline and metadata. |
| `docker-compose-dev.yml` | `src/docker/docker-compose-dev.yml` | Single-service compose file for Phase 1. |
| `frontend` | `src/data_science/streamlit/app.py` | Existing Streamlit app remains the data science presentation frontend. |

Recommended Phase 2 evolution:

```text
src/docker/
|-- docker-compose-dev.yml
|-- prediction/
|   |-- prediction.Dockerfile
|   `-- prediction_api.py
|-- training/
|   |-- training.Dockerfile
|   `-- training_api.py
`-- testing/
    |-- testing.Dockerfile
    `-- testing_script.py
```

## Step 1 - Objective And Metrics

Objective:

```text
Serve a reproducible baseline model that predicts next-day rain/no-rain.
```

Baseline model:

```text
Logistic Regression
```

Feature set:

```text
aligned_top25_shortlist
```

Main metrics:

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

The chronological split is important because this is a forecasting problem. Random splitting could leak future weather patterns into training.

## Step 2 - Environment Setup

Run from the project root:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install -e .
```

Quick import check:

```powershell
.\venv\Scripts\python.exe -c "import pandas, sklearn, pytest; print('environment ok')"
```

## Step 3 - Data And Preprocessing Inputs

Raw dataset:

```text
data/raw/weatherAUS.csv
```

Processed modeling dataset:

```text
data/processed/rain_model_dataset_aligned.csv
```

Baseline feature list:

```text
data/processed/ines_selected_top25_features_aligned.txt
```

The Phase 1 trainer does not rebuild the full feature engineering notebook pipeline. It starts from the already prepared aligned dataset produced by the data science workflow.

## Step 4 - Train The Baseline Model

Command:

```powershell
.\venv\Scripts\python.exe -m src.docker.training.training_script
```

What the command does:

1. Loads `data/processed/rain_model_dataset_aligned.csv`.
2. Loads the 25 selected baseline features.
3. Sorts rows by date.
4. Splits the data chronologically into 80 percent train and 20 percent test.
5. Builds a scikit-learn pipeline:
   - numeric median imputation
   - numeric standard scaling
   - categorical constant imputation
   - categorical one-hot encoding
   - balanced logistic regression
6. Evaluates ROC-AUC, F1, accuracy, precision, and recall.
7. Saves the artifact and metadata.

Outputs:

```text
models/phase1_baseline/logistic_baseline.joblib
models/phase1_baseline/metadata.json
models/phase1_baseline/sample_input.json
```

## Step 5 - Inspect The Saved Model Metadata

Command:

```powershell
Get-Content models\phase1_baseline\metadata.json
```

The metadata file contains:

- model name
- model role
- feature list
- categorical and numeric feature split
- threshold
- metrics
- train/test row counts
- train/test date ranges

## Step 6 - Run Unit Tests

Command:

```powershell
.\venv\Scripts\python.exe -m pytest tests
```

Expected result:

```text
4 passed
```

The tests check:

- prediction output format
- missing-feature validation
- model-info contract
- HTTP `/health` and `/predict` behavior

## Step 7 - Run The Inference API Locally

Command:

```powershell
.\venv\Scripts\python.exe -m src.docker.prediction.prediction_api --host 0.0.0.0 --port 8000
```

Available endpoints:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Confirms the API is running. |
| GET | `/model-info` | Returns model name, metrics, threshold, and feature contract. |
| POST | `/predict` | Returns rain/no-rain prediction and probabilities. |

Health check:

```powershell
Invoke-RestMethod -Method Get -Uri http://localhost:8000/health
```

Expected response:

```json
{
  "status": "ok"
}
```

Prediction example:

```powershell
$body = Get-Content models\phase1_baseline\sample_input.json -Raw
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body $body
```

Example response:

```json
{
  "model_name": "phase1_logistic_regression",
  "predicted_label": "No rain",
  "probability_rain": 0.5142254358110185,
  "probability_no_rain": 0.48577456418898146,
  "threshold": 0.58,
  "feature_count": 25
}
```

## Step 8 - Run The Streamlit Data Science App

The Streamlit app is not the MLOps API. It is the data science presentation interface.

Command:

```powershell
.\venv\Scripts\python.exe -m streamlit run src\data_science\streamlit\app.py --server.address 0.0.0.0 --server.port 8501
```

Local URL:

```text
http://localhost:8501
```

Network URL format for teammates on the same Wi-Fi:

```text
http://YOUR-WIFI-IP:8501
```

Current example from this machine:

```text
http://172.20.10.6:8501
```

## Step 9 - Build And Run With Docker

Build the image:

```powershell
docker build -f src/docker/prediction/prediction.Dockerfile -t weather-mlops-api:phase1 .
```

Run the API container:

```powershell
docker run --rm -p 8000:8000 weather-mlops-api:phase1
```

Or use the compose file:

```powershell
docker compose -f src/docker/docker-compose-dev.yml up --build
```

Check the containerized API:

```powershell
Invoke-RestMethod -Method Get -Uri http://localhost:8000/health
```

Expected response:

```json
{
  "status": "ok"
}
```

## Step 10 - What To Present To The Team

Short explanation:

> Phase 1 creates the MLOps foundation for the existing weather prediction project. We documented the objective and metrics, created a reproducible environment, trained a baseline logistic-regression model from the processed data, saved model artifacts, added unit tests, exposed predictions through a basic HTTP API, and added Docker packaging.

Demo order:

1. Show the existing Streamlit data science app on port `8501`.
2. Show this Phase 1 document.
3. Open `models/phase1_baseline/metadata.json` to show metrics and feature contract.
4. Run `pytest tests` to show automated validation.
5. Start the API on port `8000`.
6. Call `/health`.
7. Call `/model-info`.
8. Call `/predict` using `sample_input.json`.
9. Show `src/docker/prediction/prediction.Dockerfile` and `src/docker/docker-compose-dev.yml`.

## Phase 1 Done Criteria

Phase 1 is complete when all of the following commands work:

```powershell
.\venv\Scripts\python.exe -m src.docker.training.training_script
.\venv\Scripts\python.exe -m pytest tests
.\venv\Scripts\python.exe -m src.docker.prediction.prediction_api --host 0.0.0.0 --port 8000
```

And these URLs respond:

```text
http://localhost:8000/health
http://localhost:8000/model-info
```

## Known Phase 1 Limits

- The API is intentionally lightweight and uses Python's standard library HTTP server.
- Docker currently packages one prediction API container, not a full multi-service stack.
- Data and model versioning are not implemented yet.
- MLflow tracking is not implemented yet.
- CI/CD is not implemented yet.
- Monitoring and drift detection are not implemented yet.

These limits are expected. They belong to Phase 2, Phase 3, and Phase 4.

## Next Steps For Phase 2

Phase 2 should move toward the reference repository pattern:

- add MLflow experiment tracking
- add model and data versioning
- split training and prediction into separate services
- extend the existing `src/docker/` folder with service-specific Dockerfiles
- extend `src/docker/docker-compose-dev.yml`
- prepare a gateway or orchestration layer
