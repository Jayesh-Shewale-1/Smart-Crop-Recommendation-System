"""
Prediction, Input Validation, and Agronomic Knowledge Utilities.

Loads the pre-trained best model bundle from disk (models/best_crop_model.pkl)
using Joblib once per process and caches it in memory so predictions never
retrain the model on each HTTP request.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODEL_BUNDLE_PATH = MODELS_DIR / "best_crop_model.pkl"
METRICS_JSON_PATH = MODELS_DIR / "model_metrics.json"

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Generous physical validation bounds that reject impossible inputs while
# accepting real-world values slightly outside the dataset extremes.
VALIDATION_RULES: dict[str, dict[str, Any]] = {
    "N": {
        "label": "Nitrogen (N)",
        "unit": "kg/ha",
        "min": 0.0,
        "max": 200.0,
        "step": "any",
        "placeholder": "e.g., 90",
        "hint": "Typical dataset range: 0–140 kg/ha",
    },
    "P": {
        "label": "Phosphorus (P)",
        "unit": "kg/ha",
        "min": 0.0,
        "max": 200.0,
        "step": "any",
        "placeholder": "e.g., 42",
        "hint": "Typical dataset range: 5–145 kg/ha",
    },
    "K": {
        "label": "Potassium (K)",
        "unit": "kg/ha",
        "min": 0.0,
        "max": 250.0,
        "step": "any",
        "placeholder": "e.g., 43",
        "hint": "Typical dataset range: 5–205 kg/ha",
    },
    "temperature": {
        "label": "Temperature",
        "unit": "°C",
        "min": -5.0,
        "max": 55.0,
        "step": "any",
        "placeholder": "e.g., 21.5",
        "hint": "Typical dataset range: 8.8–43.7 °C",
    },
    "humidity": {
        "label": "Humidity",
        "unit": "%",
        "min": 0.0,
        "max": 100.0,
        "step": "any",
        "placeholder": "e.g., 82.0",
        "hint": "Valid relative humidity: 0–100%",
    },
    "ph": {
        "label": "Soil pH",
        "unit": "pH",
        "min": 0.0,
        "max": 14.0,
        "step": "any",
        "placeholder": "e.g., 6.5",
        "hint": "Valid pH scale: 0–14 (most crops prefer 5.5–7.5)",
    },
    "rainfall": {
        "label": "Rainfall",
        "unit": "mm",
        "min": 0.0,
        "max": 500.0,
        "step": "any",
        "placeholder": "e.g., 202.9",
        "hint": "Typical dataset range: 20.2–298.6 mm",
    },
}

# Verified agronomic guide strictly for the 22 crops present in Crop_recommendation.csv.
CROP_INFO: dict[str, dict[str, Any]] = {
    "rice": {
        "display_name": "Rice",
        "category": "Cereal",
        "emoji": "🌾",
        "season": "Kharif (Monsoon)",
        "water_need": "High",
        "soil_type": "Clayey or alluvial loam with good water retention",
        "growth_duration": "100–150 days",
        "description": "A staple cereal crop that thrives in warm, humid climates with abundant water and standing moisture during vegetative growth.",
        "considerations": [
            "Maintain proper field bunding and water management during transplanting and tillering.",
            "Split nitrogen applications (basal, tillering, and panicle initiation) to minimize leaching.",
            "Monitor regularly for blast disease and stem borers in high-humidity conditions.",
        ],
    },
    "maize": {
        "display_name": "Maize",
        "category": "Cereal",
        "emoji": "🌽",
        "season": "Kharif / Rabi",
        "water_need": "Moderate",
        "soil_type": "Well-drained loamy soil rich in organic matter",
        "growth_duration": "90–120 days",
        "description": "A versatile cereal crop used for food, fodder, and industrial products, well suited to sunny days and moderate rainfall.",
        "considerations": [
            "Ensure good drainage because maize is sensitive to prolonged waterlogging.",
            "Provide critical irrigation at knee-high, tasseling, and silking stages.",
            "Practice intercropping with legumes like cowpea or beans to sustain soil nitrogen.",
        ],
    },
    "chickpea": {
        "display_name": "Chickpea",
        "category": "Pulse",
        "emoji": "🫘",
        "season": "Rabi (Winter)",
        "water_need": "Low",
        "soil_type": "Well-drained sandy loam to black cotton soil",
        "growth_duration": "95–120 days",
        "description": "A drought-tolerant winter legume valued for its high protein content and ability to fix atmospheric nitrogen in soil.",
        "considerations": [
            "Avoid excess nitrogen fertilization since Rhizobium nodules supply most nitrogen needs.",
            "Over-irrigation during flowering can encourage vegetative overgrowth and wilt.",
            "Use raised beds or proper spacing in heavier soils to prevent root rot.",
        ],
    },
    "kidneybeans": {
        "display_name": "Kidney Beans",
        "category": "Pulse",
        "emoji": "🫘",
        "season": "Cool / Kharif Hills",
        "water_need": "Moderate",
        "soil_type": "Well-drained silt loam with neutral to slightly acidic pH",
        "growth_duration": "90–120 days",
        "description": "A nutrient-rich pulse crop preferring cool-to-mild temperatures and consistent soil moisture without waterlogging.",
        "considerations": [
            "Sensitive to frost and extreme heat during blossom set.",
            "Keep soil evenly moist during flowering and pod-filling stages.",
            "Rotate with cereal crops annually to reduce soil-borne fungal pressure.",
        ],
    },
    "pigeonpeas": {
        "display_name": "Pigeon Peas",
        "category": "Pulse",
        "emoji": "🌱",
        "season": "Kharif",
        "water_need": "Low–Moderate",
        "soil_type": "Deep well-drained loamy or medium black soil",
        "growth_duration": "140–180 days",
        "description": "A hardy deep-rooted legume suited to semi-arid regions, offering food grain, fodder, and natural soil enrichment.",
        "considerations": [
            "Tolerates dry spells well once established due to its deep taproot.",
            "Ensure fields do not retain stagnant water during early seedling growth.",
            "Scout pods carefully during flowering to manage pod borer pests early.",
        ],
    },
    "mothbeans": {
        "display_name": "Moth Beans",
        "category": "Pulse",
        "emoji": "🌿",
        "season": "Kharif (Arid)",
        "water_need": "Very Low",
        "soil_type": "Light sandy or arid loamy soil",
        "growth_duration": "70–90 days",
        "description": "An exceptionally drought-resistant legume that grows rapidly in hot, dry regions and acts as a protective ground cover.",
        "considerations": [
            "Ideal for rainfed dryland farming where rainfall is scarce and irregular.",
            "Needs minimal fertilizer inputs; excess moisture reduces pod quality.",
            "Helps reduce soil erosion on light sandy soils during dry windy periods.",
        ],
    },
    "mungbean": {
        "display_name": "Mung Bean",
        "category": "Pulse",
        "emoji": "🟢",
        "season": "Kharif / Summer",
        "water_need": "Low–Moderate",
        "soil_type": "Well-drained loamy to sandy loam soil",
        "growth_duration": "60–75 days",
        "description": "A fast-maturing warm-season pulse widely used in crop rotations to boost soil fertility and provide quick harvests.",
        "considerations": [
            "Well suited for short summer windows between cereal crops.",
            "Ensure good air circulation and avoid excessive humidity to curb powdery mildew.",
            "Harvest pods promptly as maturity approaches to reduce shattering losses.",
        ],
    },
    "blackgram": {
        "display_name": "Black Gram",
        "category": "Pulse",
        "emoji": "🫘",
        "season": "Kharif / Summer",
        "water_need": "Low–Moderate",
        "soil_type": "Fertile black or loamy soil with neutral pH",
        "growth_duration": "75–90 days",
        "description": "A warm-weather legume prized for high protein and easy integration into rice-fallow or cereal-based cropping systems.",
        "considerations": [
            "Thrives in warm temperatures with moderate humidity and good drainage.",
            "Phosphorus supplementation supports strong root nodulation and pod setting.",
            "Monitor closely for yellow mosaic virus and whitefly vectors early in growth.",
        ],
    },
    "lentil": {
        "display_name": "Lentil",
        "category": "Pulse",
        "emoji": "🥣",
        "season": "Rabi (Winter)",
        "water_need": "Low",
        "soil_type": "Well-drained sandy loam to clay loam",
        "growth_duration": "100–125 days",
        "description": "A cool-season pulse crop well adapted to residual soil moisture and low rainfall after monsoon crops.",
        "considerations": [
            "Seed inoculation with Rhizobium improves yield and reduces fertilizer cost.",
            "Avoid overly wet fields, especially during seedling emergence and pod maturity.",
            "Early weed control is critical because lentils establish slowly.",
        ],
    },
    "pomegranate": {
        "display_name": "Pomegranate",
        "category": "Fruit",
        "emoji": "🍎",
        "season": "Perennial (Semi-Arid)",
        "water_need": "Low–Moderate",
        "soil_type": "Deep loamy to gravelly well-drained soil",
        "growth_duration": "5–7 months per harvest cycle",
        "description": "A hardy fruit shrub well suited to warm, dry climates with low humidity, delivering high market value and drought resilience.",
        "considerations": [
            "Drip irrigation helps regulate moisture and prevent fruit cracking.",
            "Prune periodically to improve sunlight penetration and airflow through the canopy.",
            "Watch for bacterial blight during occasional unseasonal rains.",
        ],
    },
    "banana": {
        "display_name": "Banana",
        "category": "Fruit",
        "emoji": "🍌",
        "season": "Perennial (Tropical)",
        "water_need": "High",
        "soil_type": "Deep, rich, well-drained loamy soil",
        "growth_duration": "11–14 months to bunch harvest",
        "description": "A fast-growing tropical fruit crop demanding warm temperatures, high humidity, consistent moisture, and strong potassium supply.",
        "considerations": [
            "Potassium fertilization is essential for bunch weight and fruit quality.",
            "Use windbreaks and propping to protect tall pseudostems from storm lodging.",
            "Mulching around plants conserves soil moisture and suppresses weeds.",
        ],
    },
    "mango": {
        "display_name": "Mango",
        "category": "Fruit",
        "emoji": "🥭",
        "season": "Perennial (Summer Harvest)",
        "water_need": "Moderate",
        "soil_type": "Deep, well-drained alluvial or lateritic loam",
        "growth_duration": "Perennial (fruiting 3–5 years after planting)",
        "description": "A tropical orchard tree thriving in warm climates with distinct dry spells during flowering and moderate rainfall.",
        "considerations": [
            "Avoid excessive irrigation during flowering induction to promote strong bloom.",
            "Ensure wide spacing and annual pruning for healthy canopy management.",
            "Inspect young shoots and panicles for hoppers and anthracnose.",
        ],
    },
    "grapes": {
        "display_name": "Grapes",
        "category": "Fruit",
        "emoji": "🍇",
        "season": "Perennial",
        "water_need": "Moderate",
        "soil_type": "Well-drained sandy loam with balanced minerals",
        "growth_duration": "Perennial (annual pruning cycles)",
        "description": "A high-value vine crop requiring ample sunlight, rich phosphorus and potassium levels, and carefully managed irrigation.",
        "considerations": [
            "Trellis training systems improve fruit quality, aeration, and disease control.",
            "Avoid overhead wetness during berry ripening to minimize mildew.",
            "Soil testing helps maintain balanced potassium and micronutrient levels.",
        ],
    },
    "watermelon": {
        "display_name": "Watermelon",
        "category": "Fruit",
        "emoji": "🍉",
        "season": "Zaid (Summer)",
        "water_need": "Moderate",
        "soil_type": "Sandy loam with rapid drainage and warm soil",
        "growth_duration": "75–95 days",
        "description": "A warm-season vine crop producing juicy melons under bright sunshine, high temperatures, and controlled soil moisture.",
        "considerations": [
            "High nitrogen late in the season promotes vines rather than sweet fruits.",
            "Reduce watering slightly near harvest to boost sugar concentration.",
            "Pollination by bees is crucial for uniform fruit set and size.",
        ],
    },
    "muskmelon": {
        "display_name": "Muskmelon",
        "category": "Fruit",
        "emoji": "🍈",
        "season": "Zaid (Summer)",
        "water_need": "Low–Moderate",
        "soil_type": "Warm sandy loam with good organic content",
        "growth_duration": "70–90 days",
        "description": "A fragrant summer melon crop thriving in hot, dry weather with low rainfall and light, well-drained soils.",
        "considerations": [
            "Mulch beds to keep fruits off damp soil and prevent surface rot.",
            "Use drip irrigation to keep foliage dry and lower foliar disease risk.",
            "Harvest at full slip stage for optimal aroma and sweetness.",
        ],
    },
    "apple": {
        "display_name": "Apple",
        "category": "Fruit",
        "emoji": "🍏",
        "season": "Temperate Perennial",
        "water_need": "Moderate",
        "soil_type": "Deep, fertile, well-drained loamy soil",
        "growth_duration": "Perennial (chilling hours required)",
        "description": "A temperate orchard fruit requiring cool temperatures, sufficient winter chill, rich phosphorus and potassium, and steady rainfall.",
        "considerations": [
            "Match cultivar selection to local winter chilling-hour availability.",
            "Ensure slope or sub-surface drainage to avoid root suffocation.",
            "Practice balanced pruning and thinning to encourage consistent annual bearing.",
        ],
    },
    "orange": {
        "display_name": "Orange",
        "category": "Fruit",
        "emoji": "🍊",
        "season": "Perennial (Subtropical)",
        "water_need": "Moderate",
        "soil_type": "Deep sandy loam to light clay loam with neutral pH",
        "growth_duration": "Perennial (annual harvest cycles)",
        "description": "A popular citrus crop preferring warm subtropical temperatures, high humidity, moderate rainfall, and well-aerated soils.",
        "considerations": [
            "Citrus roots are sensitive to standing water and high soil salinity.",
            "Regular micronutrient checks (zinc, iron, magnesium) prevent leaf chlorosis.",
            "Maintain weed-free basins around trunks to protect shallow feeder roots.",
        ],
    },
    "papaya": {
        "display_name": "Papaya",
        "category": "Fruit",
        "emoji": "🧡",
        "season": "Year-round (Tropical)",
        "water_need": "Moderate–High",
        "soil_type": "Light, well-drained fertile loamy soil",
        "growth_duration": "9–11 months to first harvest",
        "description": "A quick-bearing tropical fruit plant favoring warm, humid weather and excellent drainage throughout the year.",
        "considerations": [
            "Never plant in waterlogged depressions; even brief flooding damages roots.",
            "Provide light support if exposed to strong coastal or monsoon winds.",
            "Remove virus-infected plants promptly to protect surrounding crops.",
        ],
    },
    "coconut": {
        "display_name": "Coconut",
        "category": "Plantation",
        "emoji": "🥥",
        "season": "Perennial (Coastal/Tropical)",
        "water_need": "High",
        "soil_type": "Coastal sandy loam, alluvial, or red loam",
        "growth_duration": "Perennial (year-round harvesting)",
        "description": "A versatile tropical palm well suited to humid coastal regions with abundant rainfall, warm temperatures, and sandy-loam soils.",
        "considerations": [
            "Apply organic manure and husk mulching to retain moisture in sandy soils.",
            "Ensure balanced potassium and magnesium for steady nut production.",
            "Suitable for intercropping with spices, banana, or tuber crops.",
        ],
    },
    "cotton": {
        "display_name": "Cotton",
        "category": "Commercial / Fiber",
        "emoji": "☁️",
        "season": "Kharif",
        "water_need": "Moderate",
        "soil_type": "Deep black cotton soil (Vertisol) or well-drained loam",
        "growth_duration": "150–180 days",
        "description": "A major fiber cash crop thriving in warm climates with bright sunshine, moderate rainfall, and moisture-retentive soils.",
        "considerations": [
            "Dry sunny weather during boll opening is essential for clean fiber quality.",
            "Adopt integrated pest management (IPM) to control bollworms and sucking pests.",
            "Avoid excessive nitrogen which delays maturity and invites pest pressure.",
        ],
    },
    "jute": {
        "display_name": "Jute",
        "category": "Commercial / Fiber",
        "emoji": "🧵",
        "season": "Kharif (Monsoon)",
        "water_need": "High",
        "soil_type": "Fertile alluvial delta soil with high moisture",
        "growth_duration": "110–130 days",
        "description": "A biodegradable natural fiber crop that thrives in hot, humid monsoon conditions with heavy rainfall and alluvial plains.",
        "considerations": [
            "Requires access to clean standing water for post-harvest retting.",
            "Balanced nitrogen and potassium encourage tall, uniform fiber stalks.",
            "Rotate with rice or pulses to maintain alluvial soil structure.",
        ],
    },
    "coffee": {
        "display_name": "Coffee",
        "category": "Plantation",
        "emoji": "☕",
        "season": "Perennial (Highland)",
        "water_need": "High",
        "soil_type": "Slightly acidic, humus-rich volcanic or forest loam",
        "growth_duration": "Perennial (cherry harvest seasonal)",
        "description": "A high-value shade-loving plantation crop flourishing in mild highland temperatures, high rainfall, and slightly acidic organic soils.",
        "considerations": [
            "Maintain overhead shade trees to moderate leaf temperature and moisture loss.",
            "Ensure good slope drainage and mulching to prevent soil erosion.",
            "Periodic soil pH testing helps keep nutrients bioavailable in acidic soils.",
        ],
    },
}

_MODEL_LOCK = threading.Lock()
_CACHED_BUNDLE: dict[str, Any] | None = None
_CACHED_METRICS: dict[str, Any] | None = None


def load_model_bundle(force_reload: bool = False) -> dict[str, Any]:
    """Load and cache the trained Joblib model bundle from disk."""
    global _CACHED_BUNDLE
    with _MODEL_LOCK:
        if _CACHED_BUNDLE is None or force_reload:
            if not MODEL_BUNDLE_PATH.exists():
                raise FileNotFoundError(
                    f"Trained model not found at {MODEL_BUNDLE_PATH}. "
                    "Please run `python train_model.py` first."
                )
            bundle = joblib.load(MODEL_BUNDLE_PATH)
            if not isinstance(bundle, dict) or "model" not in bundle:
                raise ValueError("Invalid model bundle format in best_crop_model.pkl.")
            _CACHED_BUNDLE = bundle
        return _CACHED_BUNDLE


def load_metrics(force_reload: bool = False) -> dict[str, Any] | None:
    """Load evaluation metrics JSON produced by train_model.py."""
    global _CACHED_METRICS
    with _MODEL_LOCK:
        if _CACHED_METRICS is None or force_reload:
            if not METRICS_JSON_PATH.exists():
                return None
            with METRICS_JSON_PATH.open("r", encoding="utf-8") as fh:
                _CACHED_METRICS = json.load(fh)
        return _CACHED_METRICS


def validate_inputs(raw_values: dict[str, Any]) -> tuple[dict[str, float] | None, dict[str, str]]:
    """
    Validate and coerce all seven soil/environmental input values.

    Returns:
        (cleaned_values, errors) — errors is empty when validation succeeds.
    """
    cleaned: dict[str, float] = {}
    errors: dict[str, str] = {}

    for key in FEATURE_COLUMNS:
        rule = VALIDATION_RULES[key]
        raw = raw_values.get(key)
        if raw is None or str(raw).strip() == "":
            errors[key] = f"{rule['label']} is required."
            continue
        try:
            value = float(str(raw).strip())
        except ValueError:
            errors[key] = f"{rule['label']} must be a valid number."
            continue

        if not np.isfinite(value):
            errors[key] = f"{rule['label']} must be a finite numeric value."
            continue

        if value < rule["min"] or value > rule["max"]:
            errors[key] = (
                f"{rule['label']} must be between {rule['min']:g} and "
                f"{rule['max']:g} {rule['unit']}."
            )
            continue

        cleaned[key] = round(value, 2)

    if errors:
        return None, errors
    return cleaned, {}


def get_crop_details(crop_key: str, crop_profiles: dict[str, Any] | None = None) -> dict[str, Any]:
    """Combine agronomic metadata with dataset-derived optimal feature ranges for a crop."""
    normalized = str(crop_key).strip().lower()
    base = CROP_INFO.get(
        normalized,
        {
            "display_name": normalized.title(),
            "category": "Supported Crop",
            "emoji": "🌱",
            "season": "Consult local extension data",
            "water_need": "Moderate",
            "soil_type": "Well-drained fertile soil",
            "growth_duration": "Varies by cultivar",
            "description": f"{normalized.title()} is supported by the trained recommendation dataset.",
            "considerations": [
                "Verify local seasonal forecasts before planting.",
                "Conduct a certified soil test to fine-tune fertilizer dosage.",
            ],
        },
    )
    info = dict(base)
    info["key"] = normalized
    if crop_profiles and normalized in crop_profiles:
        info["ranges"] = crop_profiles[normalized]
    return info


def get_all_supported_crops() -> list[dict[str, Any]]:
    """Return metadata + empirical dataset ranges strictly for crops in the trained model."""
    bundle = load_model_bundle()
    classes = bundle.get("classes", [])
    profiles = bundle.get("crop_profiles", {})
    return [get_crop_details(crop, profiles) for crop in sorted(classes)]


def predict_crop(cleaned_inputs: dict[str, float]) -> dict[str, Any]:
    """
    Predict the most suitable crop using the cached best trained model.

    Returns the top crop, calibrated/estimated model confidence (probability),
    top 3 alternatives, out-of-range warnings (if user enters values outside the
    training distribution), and detailed crop information.
    """
    bundle = load_model_bundle()
    model = bundle["model"]
    feature_cols = bundle["feature_columns"]
    model_name = bundle["model_name"]
    crop_profiles = bundle.get("crop_profiles", {})
    feature_ranges = bundle.get("feature_ranges", {})

    ordered_row = {col: cleaned_inputs[col] for col in feature_cols}
    features_df = pd.DataFrame([ordered_row], columns=feature_cols)

    predicted_label = str(model.predict(features_df)[0]).strip().lower()

    top_alternatives: list[dict[str, Any]] = []
    confidence_pct = 0.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features_df)[0]
        classes = [str(c).strip().lower() for c in model.classes_]
        ranked = sorted(zip(classes, probs), key=lambda item: item[1], reverse=True)
        for cls_name, prob in ranked[:3]:
            cls_info = get_crop_details(cls_name)
            top_alternatives.append(
                {
                    "crop": cls_name,
                    "display_name": cls_info["display_name"],
                    "emoji": cls_info["emoji"],
                    "confidence_pct": round(float(prob * 100.0), 2),
                }
            )
        confidence_pct = top_alternatives[0]["confidence_pct"]
    else:
        cls_info = get_crop_details(predicted_label)
        top_alternatives.append(
            {
                "crop": predicted_label,
                "display_name": cls_info["display_name"],
                "emoji": cls_info["emoji"],
                "confidence_pct": 100.0,
            }
        )
        confidence_pct = 100.0

    # Flag inputs that lie outside the training dataset's observed range.
    range_warnings: list[str] = []
    for col in feature_cols:
        bounds = feature_ranges.get(col)
        if not bounds:
            continue
        val = cleaned_inputs[col]
        if val < bounds["min"] or val > bounds["max"]:
            label = VALIDATION_RULES[col]["label"]
            unit = VALIDATION_RULES[col]["unit"]
            range_warnings.append(
                f"{label} ({val:g} {unit}) is outside the training dataset's observed range "
                f"({bounds['min']:g}–{bounds['max']:g} {unit}), so model confidence may be less reliable."
            )

    crop_details = get_crop_details(predicted_label, crop_profiles)

    return {
        "recommended_crop": predicted_label,
        "display_name": crop_details["display_name"],
        "confidence_pct": confidence_pct,
        "model_name": model_name,
        "model_accuracy_pct": bundle.get("accuracy_pct"),
        "inputs": ordered_row,
        "top_alternatives": top_alternatives,
        "crop_details": crop_details,
        "range_warnings": range_warnings,
    }
