"""Shared feature engineering for training and inference.

Leakage rules:
* Every lag and rolling feature is shifted by the forecast horizon inside each
  road group. A row at target time t only sees observations at t-h or earlier.
* Rolling windows are applied after the shift, so they never include t.
* The target speed at t is never a feature. Interpolated speed is never used.
* Fallback medians are computed on the training period only and saved with the
  model. Cold-start roads use road-type medians.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.constants import (
    ADVERSE_WEATHER,
    CLASS_TO_INT,
    CONGESTION_THRESHOLDS,
    CORRIDORS,
    HOLIDAY_DATES,
    PRECIP_WEATHER,
    ROAD_TYPES,
    ROADS,
    WEATHER_CATEGORIES,
    WEATHER_SEVERITY,
)

CATEGORICAL_FEATURES = ["road_id", "road_type", "corridor", "weather_main"]
CATEGORY_LEVELS = {
    "road_id": [r["road_id"] for r in ROADS],
    "road_type": ROAD_TYPES,
    "corridor": CORRIDORS,
    "weather_main": WEATHER_CATEGORIES,
}

CALENDAR_FEATURES = [
    "hour", "day_of_week", "month", "day_of_year", "week_of_year",
    "is_weekend", "is_rush_am", "is_rush_pm", "is_night", "is_holiday",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
]
WEATHER_FEATURES = [
    "temp_c", "rain_1h", "snow_1h", "clouds_all",
    "is_precip", "is_adverse", "weather_severity",
]
ROAD_FEATURES = ["lanes", "speed_limit", "free_flow_speed", "capacity", "length_km"]
LAG_FEATURES = [
    "speed_lag_1", "speed_lag_2", "speed_lag_3", "speed_lag_6", "speed_lag_12",
    "speed_lag_24", "speed_lag_48", "speed_lag_168",
    "volume_lag_1", "volume_lag_2", "volume_lag_3", "volume_lag_24", "volume_lag_168",
    "speed_roll_mean_3", "speed_roll_mean_6", "speed_roll_mean_24",
    "speed_roll_std_3", "speed_roll_std_6", "speed_roll_std_24",
    "volume_roll_mean_24", "speed_delta_1", "speed_delta_3",
    "speed_ratio_lag_1", "volume_ratio_lag_1", "congestion_lag_1",
    "incident_lag_1", "incident", "incident_severity",
]
NUMERIC_FEATURES = CALENDAR_FEATURES + WEATHER_FEATURES + ROAD_FEATURES + LAG_FEATURES
COLD_START_PREFIXES = (
    "speed_lag_", "volume_lag_", "speed_roll_", "volume_roll_",
    "speed_delta_", "speed_ratio_lag_", "volume_ratio_lag_",
    "congestion_lag_", "incident_lag_",
)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"])
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.day_of_week
    df["month"] = ts.dt.month
    df["day_of_year"] = ts.dt.day_of_year
    df["week_of_year"] = ts.dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_rush_am"] = df["hour"].between(7, 9).astype(int)
    df["is_rush_pm"] = df["hour"].between(16, 18).astype(int)
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)
    df["is_holiday"] = ts.dt.date.isin(HOLIDAY_DATES).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    weather = df["weather_main"].fillna("Clear")
    df["is_precip"] = (
        weather.isin(PRECIP_WEATHER) | (df["rain_1h"].fillna(0) > 0) | (df["snow_1h"].fillna(0) > 0)
    ).astype(int)
    df["is_adverse"] = weather.isin(ADVERSE_WEATHER).astype(int)
    df["weather_severity"] = weather.map(WEATHER_SEVERITY).fillna(0).astype(int)
    return df


def add_road_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ROAD_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _group_shift(df: pd.DataFrame, column: str, periods: int) -> pd.Series:
    return df.groupby("road_id", sort=False)[column].shift(periods)


def _group_rolling(df: pd.DataFrame, column: str, horizon: int, window: int, how: str) -> pd.Series:
    def _apply(series: pd.Series) -> pd.Series:
        shifted = series.shift(horizon)
        rolling = shifted.rolling(window, min_periods=2)
        return rolling.mean() if how == "mean" else rolling.std()

    return df.groupby("road_id", sort=False)[column].transform(_apply)


def add_lag_features(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Add past-only lag and rolling features for a direct h-step forecast."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    df = df.sort_values(["road_id", "timestamp"]).copy()
    df["congestion_ord"] = df["congestion_level"].map(CLASS_TO_INT)

    # Past-only forward fill: a missing observation uses the last observed value.
    df["_speed_ff"] = df.groupby("road_id", sort=False)["average_speed"].ffill()
    df["_volume_ff"] = df.groupby("road_id", sort=False)["traffic_volume"].ffill()
    df["_congestion_ff"] = df.groupby("road_id", sort=False)["congestion_ord"].ffill()

    for k in [1, 2, 3, 6, 12, 24, 48, 168]:
        df[f"speed_lag_{k}"] = _group_shift(df, "_speed_ff", horizon + k - 1)
    for k in [1, 2, 3, 24, 168]:
        df[f"volume_lag_{k}"] = _group_shift(df, "_volume_ff", horizon + k - 1)

    for window in [3, 6, 24]:
        df[f"speed_roll_mean_{window}"] = _group_rolling(df, "_speed_ff", horizon, window, "mean")
        df[f"speed_roll_std_{window}"] = _group_rolling(df, "_speed_ff", horizon, window, "std")
    df["volume_roll_mean_24"] = _group_rolling(df, "_volume_ff", horizon, 24, "mean")

    df["speed_delta_1"] = df["speed_lag_1"] - df["speed_lag_2"]
    df["speed_delta_3"] = df["speed_lag_1"] - df["speed_lag_3"]
    df["speed_ratio_lag_1"] = df["speed_lag_1"] / df["free_flow_speed"].replace(0, np.nan)
    df["volume_ratio_lag_1"] = df["volume_lag_1"] / df["capacity"].replace(0, np.nan)
    df["congestion_lag_1"] = _group_shift(df, "_congestion_ff", horizon)
    df["incident_lag_1"] = _group_shift(df, "incident", horizon)
    df["incident"] = df["incident"].fillna(0).astype(int)
    df["incident_severity"] = df["incident_severity"].fillna(0.0).astype(float)

    # Baseline prediction for the time-series comparison (same hour last week).
    df["seasonal_naive"] = _group_shift(df, "_speed_ff", 168)

    df = df.drop(columns=["_speed_ff", "_volume_ff", "_congestion_ff"])
    return df


def build_feature_frame(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Build the full feature frame for one horizon. Target is speed at t."""
    frame = df.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.sort_values(["road_id", "timestamp"]).reset_index(drop=True)
    frame = add_calendar_features(frame)
    frame = add_weather_features(frame)
    frame = add_road_features(frame)
    frame = add_lag_features(frame, horizon)
    return frame


def make_design_matrix(
    frame: pd.DataFrame,
    feature_columns: list[str] | None = None,
    spatial: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """One-hot encode categories and align columns to the training schema."""
    numeric = frame[NUMERIC_FEATURES].astype(float).copy()
    cat_frame = frame[CATEGORICAL_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        cat_frame[col] = pd.Categorical(cat_frame[col], categories=CATEGORY_LEVELS[col])
    dummies = pd.get_dummies(cat_frame, columns=CATEGORICAL_FEATURES, prefix_sep="__", dtype=float)
    X = pd.concat([numeric, dummies], axis=1)

    if spatial:
        X = X[[c for c in X.columns if not c.startswith(("road_id__", "corridor__"))]]

    if feature_columns is not None:
        X = X.reindex(columns=feature_columns, fill_value=0.0)
    return X, list(X.columns)


def compute_fallback(
    frame: pd.DataFrame,
    feature_columns: list[str],
    train_mask: np.ndarray | pd.Series,
) -> dict:
    """Compute training-only medians used when history is unavailable."""
    train = frame.loc[train_mask]
    numeric = [c for c in feature_columns if c in NUMERIC_FEATURES]
    global_med = train[numeric].median(numeric_only=True)
    by_road = train.groupby("road_id")[numeric].median(numeric_only=True)
    by_type = train.groupby("road_type")[numeric].median(numeric_only=True)

    def _clean(mapping: dict) -> dict:
        out = {}
        for key, value in mapping.items():
            if pd.isna(value):
                continue
            out[key] = round(float(value), 6)
        return out

    return {
        "global": _clean(global_med.to_dict()),
        "by_road": {str(road): _clean(row.to_dict()) for road, row in by_road.iterrows()},
        "by_road_type": {str(rtype): _clean(row.to_dict()) for rtype, row in by_type.iterrows()},
        "features": numeric,
    }


def fill_features(
    X: pd.DataFrame,
    frame: pd.DataFrame,
    fallback: dict,
) -> pd.DataFrame:
    """Fill missing feature values with road, road-type, then global medians."""
    X = X.copy()
    numeric = [c for c in X.columns if c in NUMERIC_FEATURES]
    by_road = fallback.get("by_road", {})
    by_type = fallback.get("by_road_type", {})
    global_med = fallback.get("global", {})

    road_fill = frame["road_id"].map(lambda r: by_road.get(str(r), {}))
    type_fill = frame["road_type"].map(lambda r: by_type.get(str(r), {}))
    for col in numeric:
        series = X[col]
        if not series.isna().any():
            continue
        road_values = road_fill.map(lambda d: d.get(col, np.nan))
        type_values = type_fill.map(lambda d: d.get(col, np.nan))
        series = series.fillna(road_values).fillna(type_values).fillna(global_med.get(col, 0.0))
        X[col] = series
    return X.fillna(0.0)


def cold_start_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove all history-derived values to simulate a sensor with no history."""
    frame = frame.copy()
    cols = [c for c in frame.columns if c.startswith(COLD_START_PREFIXES)]
    frame[cols] = np.nan
    return frame


def split_time(
    frame: pd.DataFrame,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
) -> tuple[pd.Series, pd.Series, pd.Series, dict]:
    """Chronological split by unique timestamp."""
    timestamps = pd.Series(pd.to_datetime(frame["timestamp"]).unique()).sort_values().reset_index(drop=True)
    n = len(timestamps)
    train_end = timestamps.iloc[max(0, int(n * train_fraction) - 1)]
    val_end = timestamps.iloc[max(0, int(n * (train_fraction + val_fraction)) - 1)]
    ts = pd.to_datetime(frame["timestamp"])
    train_mask = ts <= train_end
    val_mask = (ts > train_end) & (ts <= val_end)
    test_mask = ts > val_end
    return train_mask, val_mask, test_mask, {
        "train_end": str(train_end),
        "val_end": str(val_end),
        "test_start": str(val_end + pd.Timedelta(hours=1)),
        "n_timestamps": int(n),
    }


def split_random(frame: pd.DataFrame, seed: int = 42) -> tuple[pd.Series, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    u = rng.random(len(frame))
    return u < 0.70, (u >= 0.70) & (u < 0.85), u >= 0.85


def save_feature_schema(path: Path, columns: list[str], fallback: dict) -> None:
    path.write_text(json.dumps({"columns": columns, "fallback": fallback}, indent=2), encoding="utf-8")


def load_feature_schema(path: Path) -> tuple[list[str], dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["columns"], payload["fallback"]


def congestion_from_speed(speed: np.ndarray | float, free_flow: np.ndarray | float | None = None):
    """Threshold absolute speed in km/h. Used for TS model classes and the API."""
    t = CONGESTION_THRESHOLDS
    arr = np.asarray(speed, dtype=float)
    labels = np.select(
        [arr > t["free_flow"], arr >= t["moderate"], arr >= t["heavy"]],
        ["Free Flow", "Moderate", "Heavy"],
        default="Severe",
    )
    if np.isscalar(speed):
        return str(labels)
    return labels
