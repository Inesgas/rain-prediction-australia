from __future__ import annotations

import json
import threading
from urllib.request import Request, urlopen

from src.docker.prediction.prediction_api import create_server
from src.docker.prediction.prediction_script import WeatherInferenceService


class FakeModel:
    def predict_proba(self, frame):
        probability = 0.7 if frame.iloc[0]["rain_today"] == "Yes" else 0.1
        return [[1.0 - probability, probability]]


def make_service() -> WeatherInferenceService:
    return WeatherInferenceService(
        artifact={
            "model": FakeModel(),
            "model_name": "api_test_model",
            "model_role": "unit test double",
            "features": ["humidity_3pm", "rain_today"],
            "threshold": 0.58,
            "metrics": {},
        }
    )


def test_api_health_and_predict_endpoints() -> None:
    server = create_server("127.0.0.1", 0, make_service())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"

    try:
        with urlopen(f"{base_url}/health", timeout=5) as response:
            health = json.loads(response.read().decode("utf-8"))
        assert health == {"status": "ok"}

        request = Request(
            f"{base_url}/predict",
            data=json.dumps({"humidity_3pm": 70, "rain_today": "Yes"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=5) as response:
            prediction = json.loads(response.read().decode("utf-8"))
        assert prediction["predicted_label"] == "Rain"
        assert prediction["probability_rain"] == 0.7
    finally:
        server.shutdown()
        thread.join(timeout=5)
