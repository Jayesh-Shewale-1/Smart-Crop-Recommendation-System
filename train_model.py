"""
Machine Learning Training & Evaluation Pipeline
for the Smart Crop Recommendation System.

Trains and compares four Scikit-learn classifiers on Crop_recommendation.csv:
1. Random Forest Classifier
2. Decision Tree Classifier
3. K-Nearest Neighbors (with StandardScaler pipeline)
4. Support Vector Machine (RBF kernel, with StandardScaler pipeline)

Saves:
- Best model bundle (models/best_crop_model.pkl) via Joblib
- Evaluation metrics & dataset statistics (models/model_metrics.json)
- Publication-quality comparison charts (static/images/*.png)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "Crop_recommendation.csv"
MODELS_DIR = BASE_DIR / "models"
IMAGES_DIR = BASE_DIR / "static" / "images"
MODEL_BUNDLE_PATH = MODELS_DIR / "best_crop_model.pkl"
METRICS_JSON_PATH = MODELS_DIR / "model_metrics.json"

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"

FEATURE_DISPLAY_NAMES = {
    "N": "Nitrogen (N)",
    "P": "Phosphorus (P)",
    "K": "Potassium (K)",
    "temperature": "Temperature (°C)",
    "humidity": "Humidity (%)",
    "ph": "Soil pH",
    "rainfall": "Rainfall (mm)",
}

# Agriculture-themed visual palette
PRIMARY_GREEN = "#1B5E3A"
MID_GREEN = "#2E8B57"
LEAF_GREEN = "#5FA777"
EARTH_AMBER = "#B67D3B"
WARM_SAND = "#EFECE4"
DARK_INK = "#1B2A22"


def load_and_validate_dataset(csv_path: Path) -> pd.DataFrame:
    """Load dataset CSV and validate required columns and data quality."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Please place Crop_recommendation.csv in the dataset/ folder."
        )

    df = pd.read_csv(csv_path)
    missing_cols = [col for col in [*FEATURE_COLUMNS, TARGET_COLUMN] if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    df = df.copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip().str.lower()

    # Drop rows missing critical values if any exist
    before_count = len(df)
    df = df.dropna(subset=[*FEATURE_COLUMNS, TARGET_COLUMN])
    dropped = before_count - len(df)
    if dropped > 0:
        print(f"Dropped {dropped} rows containing missing values.")

    # Ensure numeric feature columns
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)

    return df


def build_candidate_models() -> dict[str, Any]:
    """Instantiate the four requested classification algorithms."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
        ),
        "K-Nearest Neighbors": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", KNeighborsClassifier(n_neighbors=5, weights="distance")),
            ]
        ),
        "Support Vector Machine": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", SVC(kernel="rbf", C=10.0, probability=True, random_state=42)),
            ]
        ),
    }


def compute_crop_profiles(df: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Compute min, max, mean, and median feature profiles per crop directly from the dataset."""
    profiles: dict[str, dict[str, dict[str, float]]] = {}
    for crop, group in df.groupby(TARGET_COLUMN):
        crop_stats: dict[str, dict[str, float]] = {}
        for col in FEATURE_COLUMNS:
            series = group[col]
            crop_stats[col] = {
                "min": round(float(series.min()), 2),
                "max": round(float(series.max()), 2),
                "mean": round(float(series.mean()), 2),
                "median": round(float(series.median()), 2),
            }
        profiles[str(crop)] = crop_stats
    return profiles


def compute_feature_ranges(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute global dataset ranges to help inform validation and UI guidance."""
    ranges: dict[str, dict[str, float]] = {}
    for col in FEATURE_COLUMNS:
        series = df[col]
        ranges[col] = {
            "min": round(float(series.min()), 2),
            "max": round(float(series.max()), 2),
            "mean": round(float(series.mean()), 2),
            "std": round(float(series.std()), 2),
        }
    return ranges


def configure_plot_style() -> None:
    """Apply clean, cohesive agriculture-themed matplotlib/seaborn styling."""
    sns.set_theme(style="whitegrid", font_scale=0.95)
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFBF8",
            "axes.edgecolor": "#D5DFD8",
            "axes.labelcolor": DARK_INK,
            "xtick.color": "#34463C",
            "ytick.color": "#34463C",
            "text.color": DARK_INK,
            "grid.color": "#E6ECE7",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "savefig.facecolor": "#FFFFFF",
        }
    )


def save_accuracy_comparison_chart(results: list[dict[str, Any]], output_path: Path) -> None:
    """Save grouped bar chart comparing Accuracy, Precision, Recall, and F1-Score."""
    model_names = [r["name"] for r in results]
    accuracy = [r["accuracy_pct"] for r in results]
    precision = [r["precision_weighted_pct"] for r in results]
    recall = [r["recall_weighted_pct"] for r in results]
    f1 = [r["f1_weighted_pct"] for r in results]

    x = np.arange(len(model_names))
    width = 0.19

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=160)
    b1 = ax.bar(x - 1.5 * width, accuracy, width, label="Accuracy", color=PRIMARY_GREEN, edgecolor="none")
    b2 = ax.bar(x - 0.5 * width, precision, width, label="Precision", color=MID_GREEN, edgecolor="none")
    b3 = ax.bar(x + 0.5 * width, recall, width, label="Recall", color=LEAF_GREEN, edgecolor="none")
    b4 = ax.bar(x + 1.5 * width, f1, width, label="F1-Score", color=EARTH_AMBER, edgecolor="none")

    min_val = min(min(accuracy), min(precision), min(recall), min(f1))
    y_floor = max(0, np.floor((min_val - 6) / 5) * 5)
    ax.set_ylim(y_floor, 102)
    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_title("Model Performance Comparison (Test Set)", fontsize=13.5, fontweight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontweight="bold", fontsize=9.8)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D5DFD8", ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.22))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=DARK_INK,
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_best_confusion_matrix_chart(
    cm: np.ndarray,
    labels: list[str],
    best_model_name: str,
    accuracy_pct: float,
    output_path: Path,
) -> None:
    """Save a crisp heatmap of the best model's confusion matrix."""
    display_labels = [lbl.title() for lbl in labels]
    n_classes = len(display_labels)
    fig_size = max(8.5, n_classes * 0.48)

    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.84), dpi=160)
    cmap = sns.light_palette(PRIMARY_GREEN, as_cmap=True)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        linewidths=0.4,
        linecolor="#EEF3EF",
        xticklabels=display_labels,
        yticklabels=display_labels,
        cbar_kws={"label": "Number of Test Samples", "shrink": 0.8},
        ax=ax,
    )
    ax.set_xlabel("Predicted Crop", fontweight="bold", labelpad=10)
    ax.set_ylabel("Actual Crop", fontweight="bold", labelpad=10)
    ax.set_title(
        f"Confusion Matrix — {best_model_name} (Test Accuracy: {accuracy_pct:.2f}%)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance_chart(
    rf_model: RandomForestClassifier,
    output_path: Path,
) -> dict[str, float]:
    """Save horizontal bar chart of Random Forest feature importances and return dict."""
    importances = rf_model.feature_importances_
    order = np.argsort(importances)
    sorted_features = [FEATURE_DISPLAY_NAMES[FEATURE_COLUMNS[i]] for i in order]
    sorted_values = importances[order] * 100.0

    colors = [LEAF_GREEN if i < len(order) - 2 else PRIMARY_GREEN for i in range(len(order))]
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
    bars = ax.barh(sorted_features, sorted_values, color=colors, height=0.62, edgecolor="none")
    ax.set_xlabel("Relative Importance (%)", fontweight="bold")
    ax.set_title("Feature Importance for Crop Prediction (Random Forest)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlim(0, max(sorted_values) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar in bars:
        w = bar.get_width()
        ax.annotate(
            f"{w:.1f}%",
            xy=(w, bar.get_y() + bar.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=DARK_INK,
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    return {
        FEATURE_COLUMNS[i]: round(float(importances[i] * 100.0), 2)
        for i in range(len(FEATURE_COLUMNS))
    }


def save_cv_comparison_chart(results: list[dict[str, Any]], output_path: Path) -> None:
    """Save cross-validation accuracy chart with error bars (±1 std dev)."""
    names = [r["name"] for r in results]
    cv_means = [r["cv_mean_pct"] for r in results]
    cv_stds = [r["cv_std_pct"] for r in results]

    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=160)
    x = np.arange(len(names))
    bar_colors = [PRIMARY_GREEN, LEAF_GREEN, MID_GREEN, EARTH_AMBER]
    bars = ax.bar(
        x,
        cv_means,
        yerr=cv_stds,
        capsize=6,
        color=bar_colors[: len(names)],
        width=0.56,
        error_kw={"ecolor": DARK_INK, "elinewidth": 1.3},
    )
    min_score = min(m - s for m, s in zip(cv_means, cv_stds))
    ax.set_ylim(max(0, np.floor((min_score - 5) / 5) * 5), 102)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontweight="bold", fontsize=9.6)
    ax.set_ylabel("5-Fold CV Accuracy (%)", fontweight="bold")
    ax.set_title("Cross-Validation Stability (5-Fold Stratified CV)", fontsize=13, fontweight="bold", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, mean_val, std_val in zip(bars, cv_means, cv_stds):
        ax.annotate(
            f"{mean_val:.2f}% (±{std_val:.2f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, mean_val + std_val),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color=DARK_INK,
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate() -> dict[str, Any]:
    """Run full ML training, evaluation, chart generation, and artifact persistence."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    print(f"Loading dataset from: {DATASET_PATH}")
    df = load_and_validate_dataset(DATASET_PATH)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    labels = sorted(y.unique().tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print(
        f"Dataset ready: {len(df)} samples | {len(labels)} crops | "
        f"Train: {len(X_train)} | Test: {len(X_test)}"
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = build_candidate_models()

    results: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}
    confusion_matrices: dict[str, np.ndarray] = {}

    for name, model in candidates.items():
        print(f"Training {name}...")
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec_weighted = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec_weighted = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

        cm = confusion_matrix(y_test, y_pred, labels=labels)
        trained_models[name] = model
        confusion_matrices[name] = cm

        metrics = {
            "name": name,
            "accuracy": round(float(acc), 6),
            "accuracy_pct": round(float(acc * 100), 2),
            "precision_weighted_pct": round(float(prec_weighted * 100), 2),
            "recall_weighted_pct": round(float(rec_weighted * 100), 2),
            "f1_weighted_pct": round(float(f1_weighted * 100), 2),
            "precision_macro_pct": round(float(prec_macro * 100), 2),
            "recall_macro_pct": round(float(rec_macro * 100), 2),
            "f1_macro_pct": round(float(f1_macro * 100), 2),
            "cv_mean_pct": round(float(cv_scores.mean() * 100), 2),
            "cv_std_pct": round(float(cv_scores.std() * 100), 2),
            "confusion_matrix": cm.tolist(),
            "uses_scaler": isinstance(model, Pipeline),
        }
        results.append(metrics)
        print(
            f"  -> Accuracy: {metrics['accuracy_pct']:.2f}% | "
            f"F1 (W): {metrics['f1_weighted_pct']:.2f}% | "
            f"CV: {metrics['cv_mean_pct']:.2f}% (+/- {metrics['cv_std_pct']:.2f}%)"
        )

    # Select best model based on validation performance:
    # primary = 5-fold CV mean accuracy, tie-breakers = test weighted F1, then test accuracy.
    best_result = max(
        results,
        key=lambda r: (r["cv_mean_pct"], r["f1_weighted_pct"], r["accuracy_pct"]),
    )
    best_name = best_result["name"]
    best_model = trained_models[best_name]
    print(f"\nBest performing model selected: {best_name} (CV: {best_result['cv_mean_pct']:.2f}%, Test Acc: {best_result['accuracy_pct']:.2f}%)")

    # Sort results descending for cleaner leaderboard display
    results_sorted = sorted(
        results,
        key=lambda r: (r["cv_mean_pct"], r["f1_weighted_pct"], r["accuracy_pct"]),
        reverse=True,
    )

    # Generate visualizations from real evaluation outputs
    save_accuracy_comparison_chart(results_sorted, IMAGES_DIR / "model_accuracy_comparison.png")
    save_best_confusion_matrix_chart(
        confusion_matrices[best_name],
        labels,
        best_name,
        best_result["accuracy_pct"],
        IMAGES_DIR / "confusion_matrix_best.png",
    )
    save_cv_comparison_chart(results_sorted, IMAGES_DIR / "cv_comparison.png")

    feature_importances = save_feature_importance_chart(
        trained_models["Random Forest"],
        IMAGES_DIR / "feature_importance.png",
    )

    crop_profiles = compute_crop_profiles(df)
    feature_ranges = compute_feature_ranges(df)
    class_counts = {str(k): int(v) for k, v in y.value_counts().sort_index().items()}

    trained_at = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")

    # Persist model bundle with Joblib (never retrained during requests)
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "classes": labels,
        "accuracy_pct": best_result["accuracy_pct"],
        "cv_mean_pct": best_result["cv_mean_pct"],
        "f1_weighted_pct": best_result["f1_weighted_pct"],
        "trained_at": trained_at,
        "dataset_rows": int(len(df)),
        "crop_profiles": crop_profiles,
        "feature_ranges": feature_ranges,
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH)
    print(f"Saved trained model bundle to: {MODEL_BUNDLE_PATH}")

    # Persist metrics JSON for the Flask dashboard
    summary: dict[str, Any] = {
        "trained_at": trained_at,
        "dataset_file": DATASET_PATH.name,
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "num_crops": len(labels),
        "crops": labels,
        "class_counts": class_counts,
        "feature_columns": FEATURE_COLUMNS,
        "feature_ranges": feature_ranges,
        "feature_importances": feature_importances,
        "best_model": best_result,
        "models": results_sorted,
    }
    with METRICS_JSON_PATH.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Saved evaluation metrics to: {METRICS_JSON_PATH}")

    return summary


if __name__ == "__main__":
    train_and_evaluate()
