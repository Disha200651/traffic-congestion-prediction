"""Paths and experiment settings shared by training and serving."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "ml" / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
FIGURE_DIR = ARTIFACT_DIR / "figures"

HORIZONS = [1, 3, 6]
PRIMARY_HORIZON = 1
RANDOM_STATE = 42
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
HELD_OUT_ROADS = ["R03", "R08", "R12"]

MODEL_NAMES = ["xgboost", "random_forest", "harmonic_ridge", "ar_ridge", "seasonal_naive"]
MODEL_LABELS = {
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
    "harmonic_ridge": "Harmonic Ridge (TS)",
    "ar_ridge": "AR-Lag Ridge (TS)",
    "seasonal_naive": "Seasonal Naive (TS)",
}
