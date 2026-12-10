"""Calibrate the simulated network from the real I-94 observations.

The calibration captures the real hourly demand shape, day-of-week and monthly
seasonality, weather mix, weather demand multipliers and temperature ranges.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.constants import DEFAULT_CALIBRATION, WEATHER_CATEGORIES
from data.download_real import load_real

PROCESSED_DIR = Path(__file__).resolve().parent / "processed"
CALIBRATION_PATH = PROCESSED_DIR / "calibration.json"


def _normalise(values: pd.Series, index: range | list[int]) -> list[float]:
    values = values.reindex(index).astype(float).fillna(0.0)
    peak = float(values.max())
    if peak <= 0:
        return [0.0 for _ in index]
    return [round(float(v) / peak, 4) for v in values]


def _safe_ratio(value: float, base: float, low: float, high: float) -> float:
    if not np.isfinite(value) or not np.isfinite(base) or base <= 0:
        return 1.0
    return float(np.clip(value / base, low, high))


def build_calibration(real: pd.DataFrame | None = None) -> dict:
    """Return a JSON-serialisable calibration dictionary."""
    if real is None:
        real = load_real()
    if real is None or real.empty:
        calibration = json.loads(json.dumps(DEFAULT_CALIBRATION))
        calibration["defaults_used"] = True
        return calibration

    df = real.copy()
    df["date_time"] = pd.to_datetime(df["date_time"])
    df["hour"] = df["date_time"].dt.hour
    df["dow"] = df["date_time"].dt.day_of_week
    df["month"] = df["date_time"].dt.month
    df["is_weekend"] = df["dow"] >= 5
    df["temp_c"] = df["temp"] - 273.15

    weekday = df[~df["is_weekend"]].groupby("hour")["traffic_volume"].mean()
    weekend = df[df["is_weekend"]].groupby("hour")["traffic_volume"].mean()
    dow = df.groupby("dow")["traffic_volume"].mean()
    month = df.groupby("month")["traffic_volume"].mean()

    # Remove the hour-of-day effect before measuring the weather demand effect.
    hour_mean = df.groupby("hour")["traffic_volume"].transform("mean")
    df["relative_volume"] = df["traffic_volume"] / hour_mean.replace(0, np.nan)
    clear_median = float(df.loc[df["weather_main"] == "Clear", "relative_volume"].median())
    if not np.isfinite(clear_median) or clear_median <= 0:
        clear_median = 1.0

    weather_share = df["weather_main"].value_counts(normalize=True)
    weather_multiplier = {}
    for weather in WEATHER_CATEGORIES:
        subset = df.loc[df["weather_main"] == weather, "relative_volume"]
        median = float(subset.median()) if len(subset) else clear_median
        weather_multiplier[weather] = round(_safe_ratio(median, clear_median, 0.55, 1.15), 4)

    temp_by_month = {}
    for m in range(1, 13):
        subset = df.loc[df["month"] == m, "temp_c"]
        temp_by_month[str(m)] = {
            "mean": round(float(subset.mean()), 2) if len(subset) else 10.0,
            "std": round(float(subset.std()), 2) if len(subset) > 1 else 5.0,
        }

    rain_prob = {}
    clouds = {}
    rain_intensity = {}
    snow_intensity = {}
    for weather in WEATHER_CATEGORIES:
        subset = df.loc[df["weather_main"] == weather]
        rain_prob[weather] = round(float((subset["rain_1h"] > 0).mean()), 4) if len(subset) else 0.0
        clouds[weather] = round(float(subset["clouds_all"].median()), 1) if len(subset) else 50.0
        wet = subset.loc[subset["rain_1h"] > 0, "rain_1h"]
        rain_intensity[weather] = round(float(wet.median()), 3) if len(wet) else 0.0
        snowy = subset.loc[subset["snow_1h"] > 0, "snow_1h"]
        snow_intensity[weather] = round(float(snowy.median()), 3) if len(snowy) else 0.0

    calibration = {
        "source": "UCI Metro Interstate Traffic Volume (I-94)",
        "rows": int(len(df)),
        "date_range": [str(df["date_time"].min()), str(df["date_time"].max())],
        "hourly_weekday": _normalise(weekday, range(24)),
        "hourly_weekend": _normalise(weekend, range(24)),
        "dow_profile": _normalise(dow, range(7)),
        "month_profile": _normalise(month, range(1, 13)),
        "weather_share": {
            w: round(float(weather_share.get(w, 0.0)), 4) for w in WEATHER_CATEGORIES
        },
        "weather_volume_multiplier": weather_multiplier,
        "temp_by_month": temp_by_month,
        "rain_prob_by_weather": rain_prob,
        "clouds_by_weather": clouds,
        "rain_intensity": {k: v for k, v in rain_intensity.items() if v > 0},
        "snow_intensity": {k: v for k, v in snow_intensity.items() if v > 0},
        "holiday_factor": 0.82,
        "defaults_used": False,
        "notes": (
            "Demand shape and weather mix are measured from real I-94 hourly data. "
            "The multi-road network is simulated because the public dataset covers "
            "one interstate segment; PeMS needs credentials."
        ),
    }
    return calibration


def save_calibration(calibration: dict) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CALIBRATION_PATH.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    return CALIBRATION_PATH


def load_calibration() -> dict:
    if CALIBRATION_PATH.exists():
        return json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    return json.loads(json.dumps(DEFAULT_CALIBRATION))


def main() -> None:
    calibration = build_calibration()
    path = save_calibration(calibration)
    print(f"[calibrate] Saved {path}")
    print(f"[calibrate] Source: {calibration['source']} ({calibration['rows']:,} rows)")
    print(f"[calibrate] Weekday peak hour: {int(np.argmax(calibration['hourly_weekday']))}:00")


if __name__ == "__main__":
    main()
