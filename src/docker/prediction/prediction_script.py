from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config.paths import PHASE1_MODEL_ARTIFACT


class InferenceError(RuntimeError):
    """Raised when a prediction cannot be produced."""


class PayloadValidationError(ValueError):
    """Raised when an inference payload does not match the model contract."""


def load_artifact(path: Path = PHASE1_MODEL_ARTIFACT) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. "
            "Run: python -m src.docker.training.training_script"
        )
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact or "features" not in artifact:
        raise InferenceError(f"Invalid model artifact: {path}")
    return artifact


class WeatherInferenceService:
    def __init__(self, artifact: dict[str, Any] | None = None, artifact_path: Path = PHASE1_MODEL_ARTIFACT) -> None:
        self.artifact = artifact if artifact is not None else load_artifact(artifact_path)
        self.model = self.artifact["model"]
        self.features = list(self.artifact["features"])
        self.threshold = float(self.artifact.get("threshold", 0.5))
        self.model_name = str(self.artifact.get("model_name", "weather_model"))
        self.model_role = str(self.artifact.get("model_role", "prediction_model"))
        self.metrics = self.artifact.get("metrics", {})

    def model_info(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_role": self.model_role,
            "feature_count": len(self.features),
            "features": self.features,
            "threshold": self.threshold,
            "metrics": self.metrics,
        }

    def validate_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise PayloadValidationError("Payload must be a JSON object.")
        missing = [feature for feature in self.features if feature not in payload]
        if missing:
            raise PayloadValidationError(f"Payload is missing required features: {missing}")
        return {feature: payload.get(feature) for feature in self.features}

    def predict_one(self, payload: dict[str, Any]) -> dict[str, Any]:
        features = self.validate_payload(payload)
        frame = pd.DataFrame([features], columns=self.features)
        try:
            probability_rain = float(self.model.predict_proba(frame)[0][1])
        except Exception as exc:  # pragma: no cover - defensive wrapper for model internals
            raise InferenceError(f"Model prediction failed: {exc}") from exc

        predicted_label = "Rain" if probability_rain >= self.threshold else "No rain"
        return {
            "model_name": self.model_name,
            "predicted_label": predicted_label,
            "probability_rain": probability_rain,
            "probability_no_rain": 1.0 - probability_rain,
            "threshold": self.threshold,
            "feature_count": len(self.features),
        }
