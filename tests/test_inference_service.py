from __future__ import annotations

import pytest

from src.docker.prediction.prediction_script import PayloadValidationError, WeatherInferenceService


class FakeModel:
    def predict_proba(self, frame):
        humidity = float(frame.iloc[0]["humidity_3pm"])
        probability = 0.8 if humidity >= 60 else 0.2
        return [[1.0 - probability, probability]]


def make_service() -> WeatherInferenceService:
    return WeatherInferenceService(
        artifact={
            "model": FakeModel(),
            "model_name": "test_model",
            "model_role": "unit test double",
            "features": ["humidity_3pm", "rain_today"],
            "threshold": 0.58,
            "metrics": {"f1": 0.5},
        }
    )


def test_predict_one_returns_rain_when_probability_crosses_threshold() -> None:
    service = make_service()

    prediction = service.predict_one({"humidity_3pm": 75, "rain_today": "Yes"})

    assert prediction["predicted_label"] == "Rain"
    assert prediction["probability_rain"] == pytest.approx(0.8)
    assert prediction["threshold"] == pytest.approx(0.58)


def test_predict_one_rejects_missing_required_features() -> None:
    service = make_service()

    with pytest.raises(PayloadValidationError, match="rain_today"):
        service.predict_one({"humidity_3pm": 75})


def test_model_info_exposes_serving_contract() -> None:
    service = make_service()

    info = service.model_info()

    assert info["model_name"] == "test_model"
    assert info["feature_count"] == 2
    assert info["features"] == ["humidity_3pm", "rain_today"]
