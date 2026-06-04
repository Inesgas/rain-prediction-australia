# MLOps Phase 1 Handoff

Deadline: June 5, 2026

This phase turns the existing data-science project into a reproducible baseline service. The retained data-science story remains the same: predict whether rainfall tomorrow exceeds 1 mm for Australian weather stations.

For the detailed step-by-step runbook and repository tree, see `docs/phase1_foundations_containerization.md`.

## Objectives And Metrics

- Business objective: produce a next-day rain/no-rain prediction that can be served through an API and monitored later.
- Target: `rain_tomorrow`, mapped from `Yes`/`No` to binary classification.
- Phase 1 baseline: logistic regression on the aligned top-25 feature set.
- Primary metrics: ROC-AUC and F1.
- Supporting metrics: accuracy, precision, recall, threshold, chronological train/test dates.
- Reference benchmark from the existing report: ROC-AUC `0.8620`, F1 `0.6300`, precision `0.5826`, recall `0.6858`.

## Environment

From the project root:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install -e .
```

For tests:

```powershell
.\venv\Scripts\python.exe -m pip install pytest
```

## Data Inputs

- Main processed training table: `data/processed/rain_model_dataset_aligned.csv`
- Baseline feature contract: `data/processed/ines_selected_top25_features_aligned.txt`
- Original raw data location: `data/raw/weatherAUS.csv`

Large raw and processed files are local project inputs. If another team member clones the repository, they need to restore or mount those files before retraining.

## Train The Baseline

```powershell
.\venv\Scripts\python.exe -m src.docker.training.training_script
```

The trainer performs a chronological 80/20 split, fits a logistic-regression pipeline with numeric imputation/scaling and categorical one-hot encoding, then writes:

- `models/phase1_baseline/logistic_baseline.joblib`
- `models/phase1_baseline/metadata.json`
- `models/phase1_baseline/sample_input.json`

## Run Unit Tests

```powershell
.\venv\Scripts\python.exe -m pytest tests
```

The tests validate the inference service contract and the basic HTTP API behavior.

## Run The Inference API

```powershell
.\venv\Scripts\python.exe -m src.docker.prediction.prediction_api --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /health`
- `GET /model-info`
- `POST /predict`

Example request:

```powershell
$body = Get-Content models\phase1_baseline\sample_input.json -Raw
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body $body
```

## Container

Build:

```powershell
docker build -f src/docker/prediction/prediction.Dockerfile -t weather-mlops-api:phase1 .
```

Run:

```powershell
docker run --rm -p 8000:8000 weather-mlops-api:phase1
```

## Phase 1 Definition Of Done

- Project objective and baseline metrics are documented.
- Reproducible local setup commands exist.
- Baseline model can be trained from the processed dataset.
- Inference API can serve predictions from the trained artifact.
- Unit tests verify the serving contract.
- A service Dockerfile exists under `src/docker/prediction/` for basic containerized serving.
