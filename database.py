"""
SQLite Database Layer for Smart Crop Recommendation System.

Stores prediction history (input parameters, recommended crop, confidence,
model used, timestamp) and contact form inquiries.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "database"
DEFAULT_DB_PATH = Path(os.environ.get("CROP_DB_PATH", str(DATA_DIR / "crop_system.db")))


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Create and return a SQLite connection with Row factory enabled."""
    target = Path(db_path) if db_path else DEFAULT_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Initialize database tables if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nitrogen REAL NOT NULL,
                phosphorus REAL NOT NULL,
                potassium REAL NOT NULL,
                temperature REAL NOT NULL,
                humidity REAL NOT NULL,
                ph REAL NOT NULL,
                rainfall REAL NOT NULL,
                recommended_crop TEXT NOT NULL,
                confidence REAL NOT NULL,
                model_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS contact_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL,
                subject TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_predictions_created_at
            ON predictions (created_at DESC)
            """
        )
        conn.commit()


def save_prediction(
    *,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
    recommended_crop: str,
    confidence: float,
    model_name: str,
    db_path: Path | None = None,
) -> int:
    """Insert a crop recommendation record and return its row ID."""
    timestamp = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall,
                recommended_crop, confidence, model_name, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                float(nitrogen),
                float(phosphorus),
                float(potassium),
                float(temperature),
                float(humidity),
                float(ph),
                float(rainfall),
                recommended_crop,
                float(confidence),
                model_name,
                timestamp,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_recent_predictions(limit: int = 20, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Fetch the most recent prediction history entries."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, nitrogen, phosphorus, potassium, temperature, humidity, ph,
                   rainfall, recommended_crop, confidence, model_name, created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [dict(row) for row in rows]


def get_prediction_stats(db_path: Path | None = None) -> dict[str, Any]:
    """Return aggregate statistics for dashboard display."""
    with get_connection(db_path) as conn:
        total_row = conn.execute("SELECT COUNT(*) AS total FROM predictions").fetchone()
        top_row = conn.execute(
            """
            SELECT recommended_crop, COUNT(*) AS cnt
            FROM predictions
            GROUP BY recommended_crop
            ORDER BY cnt DESC, recommended_crop ASC
            LIMIT 1
            """
        ).fetchone()
        avg_conf_row = conn.execute(
            "SELECT AVG(confidence) AS avg_conf FROM predictions"
        ).fetchone()
        unique_row = conn.execute(
            "SELECT COUNT(DISTINCT recommended_crop) AS unique_crops FROM predictions"
        ).fetchone()

    return {
        "total_predictions": int(total_row["total"]) if total_row else 0,
        "most_recommended": str(top_row["recommended_crop"]) if top_row else None,
        "average_confidence": (
            round(float(avg_conf_row["avg_conf"]), 2)
            if avg_conf_row and avg_conf_row["avg_conf"] is not None
            else None
        ),
        "unique_crops_predicted": int(unique_row["unique_crops"]) if unique_row else 0,
    }


def delete_prediction(prediction_id: int, db_path: Path | None = None) -> bool:
    """Delete a single prediction history row by ID."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM predictions WHERE id = ?", (int(prediction_id),))
        conn.commit()
        return cursor.rowcount > 0


def clear_predictions(db_path: Path | None = None) -> int:
    """Clear all rows from prediction history and return the count removed."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM predictions")
        conn.commit()
        return int(cursor.rowcount)


def save_contact_message(
    *,
    name: str,
    email: str,
    subject: str,
    message: str,
    db_path: Path | None = None,
) -> int:
    """Persist a contact form submission to SQLite."""
    timestamp = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO contact_messages (name, email, subject, message, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (name.strip(), email.strip(), subject.strip(), message.strip(), timestamp),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_contact_messages(limit: int = 20, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Retrieve recent contact messages."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, name, email, subject, message, created_at
            FROM contact_messages
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [dict(row) for row in rows]
