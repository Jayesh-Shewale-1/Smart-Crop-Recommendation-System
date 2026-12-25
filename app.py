"""
Smart Crop Recommendation System — Flask Web Application.

A software-only AI/ML web application that predicts the most suitable crop
from seven soil and environmental features using a pre-trained Scikit-learn
model loaded via Joblib and stores prediction history in SQLite.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)

from database import (
    clear_predictions,
    delete_prediction,
    get_prediction_stats,
    get_recent_predictions,
    init_db,
    save_contact_message,
    save_prediction,
)
from utils.prediction import (
    FEATURE_COLUMNS,
    VALIDATION_RULES,
    get_all_supported_crops,
    load_metrics,
    load_model_bundle,
    predict_crop,
    validate_inputs,
)

BASE_DIR = Path(__file__).resolve().parent
EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")

# Quick demo presets derived from typical Crop_recommendation.csv profiles
DEMO_PRESETS = [
    {
        "label": "High-Moisture Cereal",
        "values": {"N": 90, "P": 42, "K": 43, "temperature": 21.5, "humidity": 82.0, "ph": 6.5, "rainfall": 203.0},
    },
    {
        "label": "Dryland Pulse",
        "values": {"N": 40, "P": 68, "K": 80, "temperature": 18.8, "humidity": 16.5, "ph": 7.3, "rainfall": 80.0},
    },
    {
        "label": "Summer Vine",
        "values": {"N": 100, "P": 18, "K": 50, "temperature": 25.5, "humidity": 85.0, "ph": 6.5, "rainfall": 50.0},
    },
    {
        "label": "Fiber Cash Crop",
        "values": {"N": 118, "P": 46, "K": 20, "temperature": 24.0, "humidity": 80.0, "ph": 6.9, "rainfall": 80.0},
    },
    {
        "label": "Highland Plantation",
        "values": {"N": 101, "P": 28, "K": 30, "temperature": 25.5, "humidity": 59.0, "ph": 6.8, "rainfall": 158.0},
    },
]


def create_app() -> Flask:
    """Application factory for Flask."""
    app = Flask(__name__)
    app.secret_key = os.environ.get(
        "FLASK_SECRET_KEY",
        "smart-crop-dev-secret-change-in-production",
    )

    # Initialize SQLite schema on startup
    init_db()

    # Warm-load model bundle if already trained (never retrains inside a request)
    try:
        load_model_bundle()
    except FileNotFoundError:
        app.logger.warning(
            "Model file not found. Run `python train_model.py` before requesting predictions."
        )

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        metrics = load_metrics()
        best_model = metrics.get("best_model") if metrics else None
        return {
            "active_endpoint": request.endpoint or "",
            "site_name": "AgriSense AI",
            "app_title": "Smart Crop Recommendation System",
            "best_model_summary": best_model,
            "supported_crop_count": metrics.get("num_crops", 22) if metrics else 22,
        }

    @app.route("/")
    def home() -> str:
        metrics = load_metrics()
        db_stats = get_prediction_stats()
        featured_keys = {"rice", "maize", "cotton", "banana", "mango", "chickpea", "grapes", "watermelon"}
        try:
            all_crops = get_all_supported_crops()
            featured_crops = [c for c in all_crops if c["key"] in featured_keys][:8]
        except FileNotFoundError:
            all_crops = []
            featured_crops = []

        return render_template(
            "index.html",
            metrics=metrics,
            db_stats=db_stats,
            featured_crops=featured_crops,
            total_crops=len(all_crops),
        )

    @app.route("/recommend", methods=["GET", "POST"])
    def recommend() -> str:
        form_values = {col: "" for col in FEATURE_COLUMNS}
        field_errors: dict[str, str] = {}
        result: dict[str, Any] | None = None
        model_missing = False

        if request.method == "POST":
            form_values = {col: request.form.get(col, "").strip() for col in FEATURE_COLUMNS}
            cleaned, field_errors = validate_inputs(form_values)

            if not field_errors and cleaned is not None:
                try:
                    result = predict_crop(cleaned)
                    save_prediction(
                        nitrogen=cleaned["N"],
                        phosphorus=cleaned["P"],
                        potassium=cleaned["K"],
                        temperature=cleaned["temperature"],
                        humidity=cleaned["humidity"],
                        ph=cleaned["ph"],
                        rainfall=cleaned["rainfall"],
                        recommended_crop=result["display_name"],
                        confidence=result["confidence_pct"],
                        model_name=result["model_name"],
                    )
                    flash(
                        f"Recommendation generated: {result['display_name']} "
                        f"({result['confidence_pct']:.1f}% model confidence).",
                        "success",
                    )
                except FileNotFoundError as exc:
                    model_missing = True
                    flash(str(exc), "error")
                except Exception as exc:  # pragma: no cover - defensive runtime guard
                    app.logger.exception("Prediction failed")
                    flash(f"An unexpected error occurred during prediction: {exc}", "error")
            else:
                flash("Please fix the highlighted input values and try again.", "error")

        history = get_recent_predictions(limit=15)
        db_stats = get_prediction_stats()

        return render_template(
            "recommend.html",
            validation_rules=VALIDATION_RULES,
            feature_columns=FEATURE_COLUMNS,
            form_values=form_values,
            field_errors=field_errors,
            result=result,
            history=history,
            db_stats=db_stats,
            demo_presets=DEMO_PRESETS,
            model_missing=model_missing,
        )

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        """JSON REST endpoint for programmatic or AJAX crop prediction."""
        payload = request.get_json(silent=True) or {}
        cleaned, errors = validate_inputs(payload)
        if errors or cleaned is None:
            return jsonify({"ok": False, "errors": errors}), 400

        try:
            result = predict_crop(cleaned)
            record_id = save_prediction(
                nitrogen=cleaned["N"],
                phosphorus=cleaned["P"],
                potassium=cleaned["K"],
                temperature=cleaned["temperature"],
                humidity=cleaned["humidity"],
                ph=cleaned["ph"],
                rainfall=cleaned["rainfall"],
                recommended_crop=result["display_name"],
                confidence=result["confidence_pct"],
                model_name=result["model_name"],
            )
            return jsonify({"ok": True, "record_id": record_id, "prediction": result})
        except FileNotFoundError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 503
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            app.logger.exception("API prediction failed")
            return jsonify({"ok": False, "error": f"Prediction failed: {exc}"}), 500

    @app.route("/history/delete/<int:prediction_id>", methods=["POST"])
    def remove_history_item(prediction_id: int):
        if delete_prediction(prediction_id):
            flash("Prediction record removed from history.", "info")
        else:
            flash("Prediction record was not found.", "error")
        return redirect(url_for("recommend") + "#prediction-history")

    @app.route("/history/clear", methods=["POST"])
    def clear_history():
        removed = clear_predictions()
        if removed > 0:
            flash(f"Cleared {removed} prediction record(s) from history.", "info")
        else:
            flash("Prediction history is already empty.", "info")
        return redirect(url_for("recommend") + "#prediction-history")

    @app.route("/performance")
    def performance() -> str:
        metrics = load_metrics(force_reload=False)
        return render_template("performance.html", metrics=metrics)

    @app.route("/crops")
    def crops() -> str:
        try:
            all_crops = get_all_supported_crops()
        except FileNotFoundError:
            all_crops = []
            flash("Trained model not found. Run `python train_model.py` to load crop ranges.", "error")

        categories = sorted({crop["category"] for crop in all_crops})
        return render_template("crops.html", crops=all_crops, categories=categories)

    @app.route("/about")
    def about() -> str:
        metrics = load_metrics()
        return render_template("about.html", metrics=metrics)

    @app.route("/contact", methods=["GET", "POST"])
    def contact() -> str:
        form_data = {"name": "", "email": "", "subject": "", "message": ""}
        errors: dict[str, str] = {}

        if request.method == "POST":
            form_data = {
                "name": request.form.get("name", "").strip(),
                "email": request.form.get("email", "").strip(),
                "subject": request.form.get("subject", "").strip(),
                "message": request.form.get("message", "").strip(),
            }

            if len(form_data["name"]) < 2:
                errors["name"] = "Please enter your full name (at least 2 characters)."
            if not EMAIL_REGEX.match(form_data["email"]):
                errors["email"] = "Please enter a valid email address."
            if len(form_data["subject"]) < 3:
                errors["subject"] = "Please provide a short subject (at least 3 characters)."
            if len(form_data["message"]) < 10:
                errors["message"] = "Please write a message of at least 10 characters."

            if not errors:
                try:
                    save_contact_message(**form_data)
                    flash(
                        "Thank you! Your message has been saved successfully. "
                        "We appreciate your feedback on the Smart Crop Recommendation System.",
                        "success",
                    )
                    form_data = {"name": "", "email": "", "subject": "", "message": ""}
                except Exception as exc:
                    app.logger.exception("Failed to save contact message")
                    flash(f"Could not save your message: {exc}", "error")
            else:
                flash("Please review the highlighted fields before submitting.", "error")

        return render_template("contact.html", form_data=form_data, errors=errors)

    @app.route("/health")
    def health():
        model_ready = (BASE_DIR / "models" / "best_crop_model.pkl").exists()
        return jsonify(
            {
                "status": "ok" if model_ready else "degraded",
                "model_loaded": model_ready,
            }
        )

    @app.errorhandler(404)
    def page_not_found(_error):
        return (
            render_template(
                "error.html",
                code=404,
                title="Page Not Found",
                message="The page you are looking for does not exist or may have moved.",
            ),
            404,
        )

    @app.errorhandler(500)
    def internal_error(_error):
        return (
            render_template(
                "error.html",
                code=500,
                title="Something Went Wrong",
                message="An internal server error occurred. Please try again in a moment.",
            ),
            500,
        )

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
