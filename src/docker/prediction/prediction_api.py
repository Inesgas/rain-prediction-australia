from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from src.docker.prediction.prediction_script import InferenceError, PayloadValidationError, WeatherInferenceService


def _json_response(handler: BaseHTTPRequestHandler, status_code: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status_code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.end_headers()
    handler.wfile.write(body)


def make_handler(service: WeatherInferenceService) -> type[BaseHTTPRequestHandler]:
    class WeatherPredictionAPIHandler(BaseHTTPRequestHandler):
        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/health":
                _json_response(self, 200, {"status": "ok"})
                return
            if self.path == "/model-info":
                _json_response(self, 200, service.model_info())
                return
            _json_response(self, 404, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/predict":
                _json_response(self, 404, {"error": "Not found"})
                return

            content_length = int(self.headers.get("Content-Length", "0"))
            try:
                raw_body = self.rfile.read(content_length)
                payload = json.loads(raw_body.decode("utf-8"))
                prediction = service.predict_one(payload)
            except json.JSONDecodeError:
                _json_response(self, 400, {"error": "Invalid JSON body"})
                return
            except PayloadValidationError as exc:
                _json_response(self, 422, {"error": str(exc)})
                return
            except InferenceError as exc:
                _json_response(self, 500, {"error": str(exc)})
                return

            _json_response(self, 200, prediction)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return WeatherPredictionAPIHandler


def create_server(host: str, port: int, service: WeatherInferenceService | None = None) -> ThreadingHTTPServer:
    active_service = service if service is not None else WeatherInferenceService()
    return ThreadingHTTPServer((host, port), make_handler(active_service))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Phase 1 weather prediction API.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = create_server(args.host, args.port)
    print(f"Weather prediction API running on http://{args.host}:{args.port}")
    print("Endpoints: GET /health, GET /model-info, POST /predict")
    server.serve_forever()


if __name__ == "__main__":
    main()
