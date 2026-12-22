"""Flask web app: serves the UI and a small JSON API around the trained model."""
import logging

from flask import Flask, jsonify, render_template, request

from config import CHOICES, FIELD_SPECS, METRICS_PATH, MODEL_PATH
from src.predict import Predictor
from src.validation import ValidationError

log = logging.getLogger(__name__)


def create_app(model_path=MODEL_PATH, metrics_path=METRICS_PATH) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # payloads are tiny; reject anything bigger

    try:
        app.config["PREDICTOR"] = Predictor(model_path, metrics_path)
    except FileNotFoundError:
        log.warning("No trained model found. Run `python -m src.train`.")
        app.config["PREDICTOR"] = None

    def metadata() -> dict:
        predictor = app.config["PREDICTOR"]
        return {
            "fields": FIELD_SPECS,
            "choices": CHOICES,
            "model": predictor.summary() if predictor else None,
        }

    @app.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.get("/")
    def index():
        return render_template("index.html", meta=metadata())

    @app.get("/health")
    def health():
        loaded = app.config["PREDICTOR"] is not None
        return jsonify(status="ok" if loaded else "model_missing", model_loaded=loaded), (200 if loaded else 503)

    @app.get("/api/metadata")
    def api_metadata():
        return jsonify(metadata())

    @app.post("/api/predict")
    def api_predict():
        predictor = app.config["PREDICTOR"]
        if predictor is None:
            return jsonify(error="model_unavailable",
                           message="The model has not been trained yet. Run `python -m src.train`."), 503
        try:
            return jsonify(predictor.predict(request.get_json(silent=True)))
        except ValidationError as exc:
            return jsonify(error="validation_failed", fields=exc.errors), 422
        except Exception:  # noqa: BLE001 - never leak internals to the client
            log.exception("Prediction failed")
            return jsonify(error="server_error", message="Something went wrong. Please try again."), 500

    return app


app = create_app()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(host="127.0.0.1", port=5000, debug=False)
