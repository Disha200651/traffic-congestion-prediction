"""Build the analytics payload used by the dashboard and trends pages."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.constants import CLASS_NAMES, ROADS
from ml.config import ARTIFACT_DIR

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
FIGURE_LIST = [
    {"file": "hourly_profile.png", "title": "Hour-of-day speed profile", "description": "Weekday vs weekend average speed across the network."},
    {"file": "weekly_profile.png", "title": "Day-of-week pattern", "description": "Average speed and volume by weekday."},
    {"file": "weather_impact.png", "title": "Weather impact", "description": "Average speed by observed weather state."},
    {"file": "model_comparison.png", "title": "Model comparison", "description": "Test MAE for every model at the 1-hour horizon."},
    {"file": "feature_importance.png", "title": "Feature importance", "description": "Top XGBoost features, grouped by base feature."},
    {"file": "confusion_matrix_xgb.png", "title": "Confusion matrix", "description": "XGBoost congestion-level confusion matrix."},
    {"file": "residuals.png", "title": "Residual diagnostics", "description": "Actual vs predicted speed and residual distribution."},
    {"file": "generalization.png", "title": "Generalization", "description": "Seen time, unseen time, unseen roads warm and cold start."},
    {"file": "calibration.png", "title": "Real-data calibration", "description": "Real I-94 demand shape vs the simulated network."},
    {"file": "missingness.png", "title": "Missing observations", "description": "Missing speed share by corridor after injected outages."},
]


def _round(value, digits: int = 2):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return round(float(value), digits)


def _hourly(df: pd.DataFrame) -> list[dict]:
    grouped = df.groupby("hour")
    out = []
    for hour, group in grouped:
        speed = group["speed_filled"]
        out.append(
            {
                "hour": int(hour),
                "speed": _round(speed.mean()),
                "p10": _round(speed.quantile(0.10)),
                "p90": _round(speed.quantile(0.90)),
                "volume": _round(group["volume_filled"].mean(), 0),
                "congestion_share": _round(group["congestion_filled"].isin(["Heavy", "Severe"]).mean(), 4),
                "n": int(len(group)),
            }
        )
    return out


def _daily(df: pd.DataFrame) -> list[dict]:
    out = []
    for day, group in df.groupby("day_of_week"):
        out.append(
            {
                "day": int(day),
                "day_name": DAY_NAMES[int(day)],
                "speed": _round(group["speed_filled"].mean()),
                "volume": _round(group["volume_filled"].mean(), 0),
                "congestion_share": _round(group["congestion_filled"].isin(["Heavy", "Severe"]).mean(), 4),
                "n": int(len(group)),
            }
        )
    return out


def _weather(df: pd.DataFrame) -> list[dict]:
    total = len(df)
    out = []
    for weather, group in df.groupby("weather_main"):
        out.append(
            {
                "weather": str(weather),
                "speed": _round(group["speed_filled"].mean()),
                "volume": _round(group["volume_filled"].mean(), 0),
                "congestion_share": _round(group["congestion_filled"].isin(["Heavy", "Severe"]).mean(), 4),
                "count": int(len(group)),
                "share": _round(len(group) / total, 4),
            }
        )
    return sorted(out, key=lambda item: item["speed"] if item["speed"] is not None else 0)


def _heatmap(df: pd.DataFrame) -> list[list[float | None]]:
    pivot = df.pivot_table(index="day_of_week", columns="hour", values="speed_filled", aggfunc="mean")
    pivot = pivot.reindex(index=range(7), columns=range(24))
    return [[_round(value, 1) for value in row] for row in pivot.to_numpy()]


def _timeseries(df: pd.DataFrame, days: int = 14) -> list[dict]:
    end = df["timestamp"].max()
    subset = df[df["timestamp"] >= end - pd.Timedelta(days=days)].copy()
    grouped = subset.groupby("timestamp")
    out = []
    for ts, group in grouped:
        out.append(
            {
                "timestamp": str(ts),
                "speed": _round(group["speed_filled"].mean()),
                "volume": _round(group["volume_filled"].sum(), 0),
                "congestion_risk": _round(group["congestion_filled"].isin(["Heavy", "Severe"]).mean(), 4),
            }
        )
    return out


def _road_timeseries(df: pd.DataFrame, days: int = 14) -> list[dict]:
    end = df["timestamp"].max()
    subset = df[df["timestamp"] >= end - pd.Timedelta(days=days)]
    out = []
    for row in subset.itertuples():
        out.append(
            {
                "timestamp": str(row.timestamp),
                "speed": _round(row.speed_filled),
                "volume": _round(row.volume_filled, 0),
                "congestion": row.congestion_filled,
            }
        )
    return out


def _status(df: pd.DataFrame) -> list[dict]:
    out = []
    for road in ROADS:
        road_df = df[df["road_id"] == road["road_id"]].sort_values("timestamp")
        if road_df.empty:
            continue
        latest = road_df.iloc[-1]
        previous = road_df.iloc[-2] if len(road_df) > 1 else latest
        change = float(latest["speed_filled"] - previous["speed_filled"])
        spark = road_df["speed_filled"].tail(24).round(1).tolist()
        out.append(
            {
                **road,
                "speed": _round(latest["speed_filled"]),
                "volume": _round(latest["volume_filled"], 0),
                "congestion": latest["congestion_filled"],
                "ratio": _round(latest["speed_filled"] / road["free_flow_speed"], 4),
                "change_1h": _round(change),
                "trend": "improving" if change > 1.5 else ("worsening" if change < -1.5 else "steady"),
                "sparkline": spark,
                "latest_timestamp": str(latest["timestamp"]),
            }
        )
    return out


def _calibration(df: pd.DataFrame, calibration: dict) -> dict:
    weekday = df[df["day_of_week"] < 5].groupby("hour")["volume_filled"].mean().reindex(range(24)).fillna(0)
    weekend = df[df["day_of_week"] >= 5].groupby("hour")["volume_filled"].mean().reindex(range(24)).fillna(0)
    synth_weekday = (weekday / max(float(weekday.max()), 1e-6)).round(4).tolist()
    synth_weekend = (weekend / max(float(weekend.max()), 1e-6)).round(4).tolist()
    real_weekday = calibration.get("hourly_weekday", [])
    real_weekend = calibration.get("hourly_weekend", [])

    def _corr(a, b):
        if len(a) != len(b) or len(a) < 3:
            return None
        return _round(float(np.corrcoef(a, b)[0, 1]), 4)

    def _mae(a, b):
        if len(a) != len(b) or len(a) < 3:
            return None
        return _round(float(np.mean(np.abs(np.array(a) - np.array(b)))), 4)

    synth_mix = df["weather_main"].value_counts(normalize=True).round(4).to_dict()
    real_mix = calibration.get("weather_share", {})
    return {
        "source": calibration.get("source"),
        "rows": calibration.get("rows"),
        "date_range": calibration.get("date_range"),
        "real_weekday": real_weekday,
        "real_weekend": real_weekend,
        "synthetic_weekday": synth_weekday,
        "synthetic_weekend": synth_weekend,
        "correlation_weekday": _corr(real_weekday, synth_weekday),
        "correlation_weekend": _corr(real_weekend, synth_weekend),
        "mae_weekday": _mae(real_weekday, synth_weekday),
        "mae_weekend": _mae(real_weekend, synth_weekend),
        "weather_mix_real": real_mix,
        "weather_mix_synthetic": synth_mix,
        "notes": calibration.get("notes"),
    }


def build_analytics(df: pd.DataFrame, metrics: dict) -> dict:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["is_weekend"] = df["day_of_week"] >= 5
    df = df.sort_values(["road_id", "timestamp"])

    status = _status(df)
    road_meta = {road["road_id"]: road for road in ROADS}
    roads = []
    for item in status:
        roads.append({**road_meta[item["road_id"]], **item})

    hourly = {"all": _hourly(df)}
    daily = {"all": _daily(df)}
    weather = {"all": _weather(df)}
    heatmap = {"all": _heatmap(df)}
    timeseries = {"all": _timeseries(df)}
    for road_id, group in df.groupby("road_id"):
        hourly[road_id] = _hourly(group)
        daily[road_id] = _daily(group)
        weather[road_id] = _weather(group)
        heatmap[road_id] = _heatmap(group)
        timeseries[road_id] = _road_timeseries(group)

    avg_speed = float(df["speed_filled"].mean())
    avg_volume = float(df["volume_filled"].mean())
    mix = df["congestion_filled"].value_counts(normalize=True).reindex(CLASS_NAMES).fillna(0)
    peak_hour_row = min(hourly["all"], key=lambda item: item["speed"] if item["speed"] is not None else 999)
    road_ratios = df.groupby("road_id").apply(
        lambda g: g["speed_filled"].mean() / g["free_flow_speed"].mean(), include_groups=False
    )
    worst_road = str(road_ratios.idxmin())
    best_road = str(road_ratios.idxmax())
    primary = metrics.get("models", {}).get(str(metrics.get("primary_horizon", 1)), {})
    xgb = primary.get("xgboost", {})
    rf = primary.get("random_forest", {})
    ts_models = ["harmonic_ridge", "ar_ridge", "seasonal_naive"]
    best_ts = min(
        (name for name in ts_models if name in primary),
        key=lambda name: primary[name]["regression"]["mae"],
        default=None,
    )
    generalization = metrics.get("generalization", {})
    unseen = generalization.get("unseen_roads", {})
    calibration = metrics.get("calibration", {})

    overview = {
        "rows": int(len(df)),
        "roads": int(df["road_id"].nunique()),
        "start": str(df["timestamp"].min()),
        "end": str(df["timestamp"].max()),
        "latest_timestamp": str(df["timestamp"].max()),
        "avg_speed": _round(avg_speed),
        "avg_volume": _round(avg_volume, 0),
        "congestion_mix": {name: _round(mix[name], 4) for name in CLASS_NAMES},
        "heavy_share": _round(float(mix["Heavy"] + mix["Severe"]), 4),
        "peak_hour": int(peak_hour_row["hour"]),
        "peak_hour_speed": peak_hour_row["speed"],
        "worst_road": worst_road,
        "worst_road_name": road_meta.get(worst_road, {}).get("name", worst_road),
        "best_road": best_road,
        "best_road_name": road_meta.get(best_road, {}).get("name", best_road),
        "weather_impact": weather["all"],
        "model": {
            "name": "XGBoost",
            "mae": xgb.get("regression", {}).get("mae"),
            "rmse": xgb.get("regression", {}).get("rmse"),
            "r2": xgb.get("regression", {}).get("r2"),
            "f1_weighted": xgb.get("classification", {}).get("f1_weighted"),
            "rf_mae": rf.get("regression", {}).get("mae"),
            "best_ts": best_ts,
            "best_ts_mae": primary.get(best_ts, {}).get("regression", {}).get("mae") if best_ts else None,
        },
        "generalization": {
            "seen_time_mae": generalization.get("seen_time", {}).get("xgboost", {}).get("regression", {}).get("mae"),
            "unseen_time_mae": xgb.get("regression", {}).get("mae"),
            "unseen_roads_warm_mae": unseen.get("warm", {}).get("xgboost", {}).get("regression", {}).get("mae"),
            "unseen_roads_cold_mae": unseen.get("cold", {}).get("xgboost", {}).get("regression", {}).get("mae"),
            "held_out_roads": unseen.get("held_out_roads", []),
        },
        "data_quality": {
            "missing_speed_pct": metrics.get("dataset", {}).get("missing_speed_pct"),
            "missing_volume_pct": metrics.get("dataset", {}).get("missing_volume_pct"),
            "missing_weather_pct": metrics.get("dataset", {}).get("missing_weather_pct"),
            "outliers_removed": metrics.get("dataset", {}).get("outliers_removed"),
            "weather_imputed_rows": metrics.get("dataset", {}).get("weather_imputed_rows"),
            "calibration_source": calibration.get("source"),
            "calibration_rows": calibration.get("rows"),
        },
    }

    return {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "overview": overview,
        "roads": roads,
        "hourly": hourly,
        "daily": daily,
        "weather": weather,
        "heatmap": heatmap,
        "timeseries": timeseries,
        "status": status,
        "calibration": _calibration(df, calibration),
        "figures": FIGURE_LIST,
        "model_snapshot": {
            "primary": xgb,
            "random_forest": rf,
            "best_ts": best_ts,
            "generalization": generalization,
        },
    }
