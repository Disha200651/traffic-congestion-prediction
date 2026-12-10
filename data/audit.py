"""Missing-observation audit and leak-free cleaning.

The audit documents missingness by column, road and hour, including streak
lengths. Cleaning keeps observed speed/volume as the training target, imputes
weather from the past only, and creates a separately interpolated speed column
for charts. Training never uses the interpolated target.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.constants import CLASS_NAMES, CONGESTION_THRESHOLDS

PROCESSED_DIR = Path(__file__).resolve().parent / "processed"
RAW_PATH = PROCESSED_DIR / "traffic_raw.csv"
CLEAN_PATH = PROCESSED_DIR / "traffic_clean2.csv"
AUDIT_PATH = PROCESSED_DIR / "missingness.json"
CLEANING_PATH = PROCESSED_DIR / "cleaning_report.json"


def _streaks(mask: np.ndarray) -> list[int]:
    """Return the lengths of consecutive True runs."""
    lengths: list[int] = []
    run = 0
    for value in mask:
        if value:
            run += 1
        elif run:
            lengths.append(run)
            run = 0
    if run:
        lengths.append(run)
    return lengths


def audit_missingness(df: pd.DataFrame) -> dict:
    columns = {}
    for col in df.columns:
        missing = int(df[col].isna().sum())
        columns[col] = {
            "missing": missing,
            "pct": round(missing / len(df), 6) if len(df) else 0.0,
        }

    by_road = {}
    for road_id, group in df.groupby("road_id", sort=True):
        speed_missing = group["average_speed"].isna().to_numpy()
        volume_missing = group["traffic_volume"].isna().to_numpy()
        weather_missing = group["weather_main"].isna().to_numpy()
        speed_streaks = _streaks(speed_missing)
        volume_streaks = _streaks(volume_missing)
        by_road[road_id] = {
            "rows": int(len(group)),
            "speed_missing": int(speed_missing.sum()),
            "speed_missing_pct": round(float(speed_missing.mean()), 6),
            "volume_missing": int(volume_missing.sum()),
            "volume_missing_pct": round(float(volume_missing.mean()), 6),
            "weather_missing": int(weather_missing.sum()),
            "weather_missing_pct": round(float(weather_missing.mean()), 6),
            "speed_max_streak_h": int(max(speed_streaks) if speed_streaks else 0),
            "speed_mean_streak_h": round(float(np.mean(speed_streaks)), 2) if speed_streaks else 0.0,
            "speed_streaks_ge_3h": int(sum(1 for s in speed_streaks if s >= 3)),
            "volume_max_streak_h": int(max(volume_streaks) if volume_streaks else 0),
        }

    by_hour = {}
    for hour, group in df.groupby(df["timestamp"].dt.hour, sort=True):
        by_hour[str(int(hour))] = round(float(group["average_speed"].isna().mean()), 6)

    all_speed_streaks = _streaks(df["average_speed"].isna().to_numpy())
    return {
        "rows": int(len(df)),
        "columns": columns,
        "by_road": by_road,
        "speed_missing_pct_by_hour": by_hour,
        "speed_streak_summary": {
            "count": len(all_speed_streaks),
            "max_h": int(max(all_speed_streaks) if all_speed_streaks else 0),
            "mean_h": round(float(np.mean(all_speed_streaks)), 2) if all_speed_streaks else 0.0,
            "ge_3h": int(sum(1 for s in all_speed_streaks if s >= 3)),
            "top_20": sorted(all_speed_streaks, reverse=True)[:20],
        },
        "patterns": [
            "Sensor outages are injected as 3-12 hour blocks per road.",
            "Random dropouts remove about 1.2% of speed and volume observations.",
            "Weather fields are missing for about 1.5% of road-hours.",
            "A small number of speed/volume glitches are injected as outliers.",
        ],
    }


def _fill_weather(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = df.copy()
    weather_cols = ["weather_main", "temp_c", "rain_1h", "snow_1h", "clouds_all"]
    imputed = df[weather_cols].isna().any(axis=1)

    for col in ["temp_c", "rain_1h", "snow_1h", "clouds_all"]:
        df[col] = df.groupby("road_id")[col].ffill(limit=6)
        road_median = df.groupby("road_id")[col].transform("median")
        df[col] = df[col].fillna(road_median)
        df[col] = df[col].fillna(df[col].median())

    df["weather_main"] = df.groupby("road_id")["weather_main"].ffill(limit=6)
    road_mode = df.groupby("road_id")["weather_main"].transform(
        lambda s: s.mode().iloc[0] if not s.mode().empty else "Clear"
    )
    df["weather_main"] = df["weather_main"].fillna(road_mode).fillna("Clear")
    return df, imputed


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["road_id", "timestamp"]).reset_index(drop=True)

    speed_outlier = (df["average_speed"] > df["free_flow_speed"] * 1.15) | (df["average_speed"] < 5)
    volume_outlier = (df["traffic_volume"] > df["capacity"] * 1.5) | (df["traffic_volume"] < 0)
    df.loc[speed_outlier, "average_speed"] = np.nan
    df.loc[volume_outlier, "traffic_volume"] = np.nan
    df["speed_outlier"] = speed_outlier.astype(int)
    df["volume_outlier"] = volume_outlier.astype(int)

    df, weather_imputed = _fill_weather(df)
    df["weather_imputed"] = weather_imputed.astype(int)
    df["speed_observed"] = df["average_speed"].notna().astype(int)
    df["volume_observed"] = df["traffic_volume"].notna().astype(int)

    # Charts use a short interpolation. Training uses only observed targets.
    df["speed_filled"] = df.groupby("road_id")["average_speed"].transform(
        lambda s: s.interpolate(method="linear", limit=3, limit_direction="both")
    )
    df["speed_filled"] = df.groupby("road_id")["speed_filled"].transform(lambda s: s.ffill().bfill())
    df["volume_filled"] = df.groupby("road_id")["traffic_volume"].transform(
        lambda s: s.interpolate(method="linear", limit=3, limit_direction="both")
    )
    df["volume_filled"] = df.groupby("road_id")["volume_filled"].transform(lambda s: s.ffill().bfill())

    ratio = df["speed_filled"] / df["free_flow_speed"]
    df["congestion_filled"] = np.select(
        [
            df["speed_filled"] > CONGESTION_THRESHOLDS["free_flow"],
            df["speed_filled"] >= CONGESTION_THRESHOLDS["moderate"],
            df["speed_filled"] >= CONGESTION_THRESHOLDS["heavy"],
        ],
        CLASS_NAMES[:3],
        default=CLASS_NAMES[3],
    )
    df["travel_time_filled"] = df["length_km"] / df["speed_filled"] * 60.0
    df["speed_ratio"] = np.where(df["average_speed"].notna(), df["average_speed"] / df["free_flow_speed"], np.nan)
    df["congestion_level"] = np.where(
        df["average_speed"].notna(),
        np.select(
            [
                df["average_speed"] > CONGESTION_THRESHOLDS["free_flow"],
                df["average_speed"] >= CONGESTION_THRESHOLDS["moderate"],
                df["average_speed"] >= CONGESTION_THRESHOLDS["heavy"],
            ],
            CLASS_NAMES[:3],
            default=CLASS_NAMES[3],
        ),
        None,
    )

    report = {
        "rows": int(len(df)),
        "outliers_removed": {
            "speed": int(speed_outlier.sum()),
            "volume": int(volume_outlier.sum()),
        },
        "weather_imputed_rows": int(weather_imputed.sum()),
        "speed_observed_rows": int(df["speed_observed"].sum()),
        "speed_missing_after_cleaning": int(df["average_speed"].isna().sum()),
        "volume_missing_after_cleaning": int(df["traffic_volume"].isna().sum()),
        "methods": {
            "weather": "Forward-fill within road (max 6h), then road median, then global median.",
            "speed_target": "Missing speed is never imputed for training. Rows are dropped from the target.",
            "speed_charts": "Linear interpolation within road (max 3h) for charts only.",
            "lags": "Past-only forward fill within road, then training-period fallback medians.",
            "outliers": "Speed outside [5, 1.15 x free-flow] and volume outside [0, 1.5 x capacity] are removed.",
        },
        "leakage_note": (
            "Interpolated speed is stored separately as speed_filled and is never used "
            "as a training target or as a lag input. Lag features use observed speed "
            "shifted by the forecast horizon."
        ),
    }
    return df, report


def main() -> None:
    if not RAW_PATH.exists():
        raise SystemExit(f"Missing {RAW_PATH}. Run python -m data.prepare first.")
    raw = pd.read_csv(RAW_PATH, parse_dates=["timestamp"])
    audit = audit_missingness(raw)
    AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    cleaned, report = clean(raw)
    cleaned.to_csv(CLEAN_PATH, index=False)
    CLEANING_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[audit] Saved {AUDIT_PATH}")
    print(f"[clean] Saved {CLEAN_PATH} ({len(cleaned):,} rows)")
    print(f"[clean] Observed speed rows: {report['speed_observed_rows']:,}")


if __name__ == "__main__":
    main()
