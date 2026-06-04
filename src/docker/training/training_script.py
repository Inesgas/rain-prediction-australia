from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config.paths import (
    ALIGNED_TOP25_FEATURES,
    BASE_DIR,
    DATE_COLUMN,
    PHASE1_BASELINE_DIR,
    PHASE1_DEFAULT_THRESHOLD,
    RAIN_MODEL_DATASET_ALIGNED,
    TARGET_COLUMN,
)


def load_feature_names(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _json_safe(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def build_pipeline(categorical_features: list[str], numeric_features: list[str]) -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def train_baseline(
    dataset_path: Path = RAIN_MODEL_DATASET_ALIGNED,
    features_path: Path = ALIGNED_TOP25_FEATURES,
    output_dir: Path = PHASE1_BASELINE_DIR,
    threshold: float = PHASE1_DEFAULT_THRESHOLD,
) -> dict[str, Path]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {dataset_path}")
    if not features_path.exists():
        raise FileNotFoundError(f"Feature list not found: {features_path}")

    feature_names = load_feature_names(features_path)
    required_columns = [DATE_COLUMN, TARGET_COLUMN, *feature_names]

    df = pd.read_csv(dataset_path, usecols=lambda column: column in required_columns)
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    df = df.dropna(subset=[DATE_COLUMN, TARGET_COLUMN]).copy()
    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    df = df.dropna(subset=[DATE_COLUMN]).sort_values(DATE_COLUMN).reset_index(drop=True)
    y = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    valid_target = y.notna()
    df = df.loc[valid_target].reset_index(drop=True)
    y = y.loc[valid_target].astype(int).reset_index(drop=True)

    X = df[feature_names]
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_features = [feature for feature in feature_names if feature not in categorical_features]

    split_index = int(len(df) * 0.8)
    if split_index <= 0 or split_index >= len(df):
        raise ValueError("Dataset is too small for an 80/20 chronological split.")

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    model = build_pipeline(categorical_features, numeric_features)
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1": float(f1_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "threshold": float(threshold),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_start_date": df[DATE_COLUMN].iloc[0].date().isoformat(),
        "train_end_date": df[DATE_COLUMN].iloc[split_index - 1].date().isoformat(),
        "test_start_date": df[DATE_COLUMN].iloc[split_index].date().isoformat(),
        "test_end_date": df[DATE_COLUMN].iloc[-1].date().isoformat(),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "logistic_baseline.joblib"
    metadata_path = output_dir / "metadata.json"
    sample_input_path = output_dir / "sample_input.json"

    artifact = {
        "model": model,
        "model_name": "phase1_logistic_regression",
        "model_role": "MLOps Phase 1 interpretable baseline",
        "feature_set_name": "aligned_top25_shortlist",
        "features": feature_names,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "target": TARGET_COLUMN,
        "threshold": float(threshold),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
    }
    joblib.dump(artifact, artifact_path)

    metadata = {key: value for key, value in artifact.items() if key != "model"}
    metadata["artifact_path"] = str(artifact_path.relative_to(BASE_DIR))
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    sample_row = X_test.iloc[0].to_dict()
    sample_input = {feature: _json_safe(sample_row.get(feature)) for feature in feature_names}
    sample_input_path.write_text(json.dumps(sample_input, indent=2), encoding="utf-8")

    return {
        "artifact_path": artifact_path,
        "metadata_path": metadata_path,
        "sample_input_path": sample_input_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the MLOps Phase 1 logistic baseline.")
    parser.add_argument("--dataset", type=Path, default=RAIN_MODEL_DATASET_ALIGNED)
    parser.add_argument("--features", type=Path, default=ALIGNED_TOP25_FEATURES)
    parser.add_argument("--output-dir", type=Path, default=PHASE1_BASELINE_DIR)
    parser.add_argument("--threshold", type=float, default=PHASE1_DEFAULT_THRESHOLD)
    args = parser.parse_args()

    outputs = train_baseline(
        dataset_path=args.dataset,
        features_path=args.features,
        output_dir=args.output_dir,
        threshold=args.threshold,
    )
    print(json.dumps({key: str(value) for key, value in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
