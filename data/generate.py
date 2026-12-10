"""Generate a realistic multi-road, multi-week traffic dataset.

The network is simulated, but its demand shape, weather mix and seasonality are
calibrated from the real UCI I-94 dataset. Speed is derived with a BPR
(Bureau of Public Roads) congestion function so the speed/congestion link is
transparent. Sensor outages, random dropouts and glitches are injected so the
missing-data audit is meaningful.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.calibrate import load_calibration
from data.constants import (
    CLASS_NAMES,
    CONGESTION_THRESHOLDS,
    DATASET_END,
    DATASET_HOURS,
    HOLIDAYS_2026,
    ROADS,
    SEED,
    WEATHER_CATEGORIES,
    WEATHER_SPEED_FACTOR,
)

PROCESSED_DIR = Path(__file__).resolve().parent / "processed"
RAW_PATH = PROCESSED_DIR / "traffic_raw.csv"
ROADS_PATH = PROCESSED_DIR / "roads.csv"
META_PATH = PROCESSED_DIR / "generation_meta.json"


def congestion_from_speed(speed: np.ndarray | float):
    """Map absolute speed in km/h to a congestion tier."""
    t = CONGESTION_THRESHOLDS
    if isinstance(speed, (int, float, np.floating)):
        if speed > t["free_flow"]:
            return CLASS_NAMES[0]
        if speed >= t["moderate"]:
            return CLASS_NAMES[1]
        if speed >= t["heavy"]:
            return CLASS_NAMES[2]
        return CLASS_NAMES[3]
    speed_arr = np.asarray(speed, dtype=float)
    return np.select(
        [speed_arr > t["free_flow"], speed_arr >= t["moderate"], speed_arr >= t["heavy"]],
        CLASS_NAMES[:3],
        default=CLASS_NAMES[3],
    )


def _weather_series(calibration: dict, timestamps: pd.DatetimeIndex, rng: np.random.Generator):
    """Markov weather with persistence, plus temperature and precipitation."""
    n = len(timestamps)
    shares = np.array([calibration["weather_share"].get(w, 0.0) for w in WEATHER_CATEGORIES], dtype=float)
    if shares.sum() <= 0:
        shares = np.ones(len(WEATHER_CATEGORIES))
    shares = shares / shares.sum()

    weather_idx = np.empty(n, dtype=int)
    weather_idx[0] = rng.choice(len(WEATHER_CATEGORIES), p=shares)
    persistence = 0.86
    for i in range(1, n):
        if rng.random() < persistence:
            weather_idx[i] = weather_idx[i - 1]
        else:
            weather_idx[i] = rng.choice(len(WEATHER_CATEGORIES), p=shares)
    weather = np.array([WEATHER_CATEGORIES[i] for i in weather_idx], dtype=object)

    month = timestamps.month.to_numpy()
    hour = timestamps.hour.to_numpy()
    temp_mean = np.array([calibration["temp_by_month"][str(m)]["mean"] for m in month])
    temp_std = np.array([calibration["temp_by_month"][str(m)]["std"] for m in month])
    diurnal = 5.0 * np.sin(2 * np.pi * (hour - 9) / 24.0)
    temp = temp_mean + diurnal + rng.normal(0, np.maximum(temp_std * 0.35, 1.0), n)
    temp = np.where(weather == "Snow", np.minimum(temp, -0.5), temp)
    temp = np.where(np.isin(weather, ["Rain", "Drizzle", "Thunderstorm", "Squall"]), temp - 1.5, temp)

    clouds = np.array([calibration["clouds_by_weather"].get(w, 60.0) for w in weather])
    clouds = np.clip(clouds + rng.normal(0, 8, n), 0, 100)

    rain = np.zeros(n)
    snow = np.zeros(n)
    for i, w in enumerate(weather):
        if w in calibration["rain_intensity"] and rng.random() < calibration["rain_prob_by_weather"].get(w, 0.0):
            mean = calibration["rain_intensity"][w]
            rain[i] = rng.gamma(shape=1.4, scale=max(mean, 0.05) / 1.4)
        if w in calibration["snow_intensity"] and rng.random() < 0.75:
            mean = calibration["snow_intensity"][w]
            snow[i] = rng.gamma(shape=1.4, scale=max(mean, 0.05) / 1.4)

    return weather, temp, rain, snow, clouds


def _incidents(n: int, rng: np.random.Generator, probability: float = 0.0018):
    incident = np.zeros(n, dtype=int)
    severity = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        if rng.random() < probability:
            duration = int(rng.integers(1, 5))
            sev = float(rng.uniform(0.45, 0.85))
            incident[i : i + duration] = 1
            severity[i : i + duration] = sev
            i += duration
        else:
            i += 1
    return incident, severity


def generate(calibration: dict | None = None, seed: int = SEED) -> pd.DataFrame:
    calibration = calibration or load_calibration()
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(DATASET_END)
    timestamps = pd.date_range(end=end, periods=DATASET_HOURS, freq="h")
    n = len(timestamps)

    weather, temp, rain, snow, clouds = _weather_series(calibration, timestamps, rng)
    hour = timestamps.hour.to_numpy()
    dow = timestamps.day_of_week.to_numpy()
    month = timestamps.month.to_numpy()
    is_weekend = dow >= 5
    date_keys = timestamps.strftime("%Y-%m-%d")
    holiday_name = np.array([HOLIDAYS_2026.get(d, (None, 1.0))[0] for d in date_keys], dtype=object)
    holiday_factor = np.array([HOLIDAYS_2026.get(d, (None, 1.0))[1] for d in date_keys], dtype=float)

    weekday_shape = np.array(calibration["hourly_weekday"])
    weekend_shape = np.array(calibration["hourly_weekend"])
    hour_shape = np.where(is_weekend, weekend_shape[hour], weekday_shape[hour])
    dow_profile = np.array(calibration["dow_profile"])
    weekday_mean = max(float(np.mean(dow_profile[:5])), 1e-6)
    weekend_mean = max(float(np.mean(dow_profile[5:])), 1e-6)
    dow_factor = np.where(is_weekend, dow_profile[dow] / weekend_mean, dow_profile[dow] / weekday_mean)
    month_profile = np.array(calibration["month_profile"])
    month_factor = month_profile[month - 1] / max(float(np.mean(month_profile)), 1e-6)
    weather_mult = np.array([calibration["weather_volume_multiplier"].get(w, 1.0) for w in weather])
    weather_speed = np.array([WEATHER_SPEED_FACTOR.get(w, 0.95) for w in weather])

    frames = []
    for road in ROADS:
        incident, severity = _incidents(n, rng)
        slow_wave = 1.0 + 0.035 * np.sin(2 * np.pi * np.arange(n) / (24 * 21) + rng.uniform(0, 2 * np.pi))
        base = (
            road["capacity"]
            * road["demand_factor"]
            * hour_shape
            * dow_factor
            * month_factor
            * holiday_factor
            * weather_mult
            * slow_wave
        )
        volume = base * rng.lognormal(mean=0.0, sigma=0.055, size=n)
        volume = np.clip(volume, 0, road["capacity"] * 1.35)

        incident_capacity = 1.0 - 0.45 * severity
        v_c = volume / np.maximum(road["capacity"] * incident_capacity, 1.0)
        speed = road["free_flow_speed"] / (1.0 + road["alpha"] * np.power(v_c, road["beta"]))
        speed = speed * weather_speed * (1.0 - 0.22 * severity)
        speed = speed * rng.lognormal(mean=0.0, sigma=0.035, size=n)
        speed = np.clip(speed, 8.0, road["free_flow_speed"] * 1.03)
        travel_time = road["length_km"] / speed * 60.0
        ratio = speed / road["free_flow_speed"]
        congestion = congestion_from_speed(speed)

        frame = pd.DataFrame(
            {
                "timestamp": timestamps,
                "road_id": road["road_id"],
                "road_name": road["name"],
                "road_type": road["road_type"],
                "corridor": road["corridor"],
                "lanes": road["lanes"],
                "speed_limit": road["speed_limit"],
                "free_flow_speed": road["free_flow_speed"],
                "capacity": road["capacity"],
                "length_km": road["length_km"],
                "weather_main": weather,
                "temp_c": np.round(temp, 2),
                "rain_1h": np.round(rain, 3),
                "snow_1h": np.round(snow, 3),
                "clouds_all": np.round(clouds, 1),
                "holiday_name": holiday_name,
                "is_holiday": (holiday_name != None).astype(int),  # noqa: E711
                "traffic_volume": np.round(volume, 1),
                "average_speed": np.round(speed, 2),
                "travel_time_min": np.round(travel_time, 2),
                "congestion_level": congestion,
                "speed_ratio": np.round(ratio, 4),
                "incident": incident,
                "incident_severity": np.round(severity, 3),
            }
        )
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["road_id", "timestamp"]).reset_index(drop=True)

    # Inject sensor outages, random dropouts, weather gaps and glitches.
    speed = df["average_speed"].to_numpy(dtype=float).copy()
    volume = df["traffic_volume"].to_numpy(dtype=float).copy()
    travel = df["travel_time_min"].to_numpy(dtype=float).copy()
    weather_main = df["weather_main"].astype(object).to_numpy(copy=True)
    temp_arr = df["temp_c"].to_numpy(dtype=float).copy()
    rain_arr = df["rain_1h"].to_numpy(dtype=float).copy()
    snow_arr = df["snow_1h"].to_numpy(dtype=float).copy()
    clouds_arr = df["clouds_all"].to_numpy(dtype=float).copy()

    road_codes = df["road_id"].to_numpy()
    for road_id in df["road_id"].unique():
        idx = np.flatnonzero(road_codes == road_id)
        for _ in range(4):
            start = int(rng.integers(0, max(1, len(idx) - 14)))
            length = int(rng.integers(3, 13))
            window = idx[start : start + length]
            speed[window] = np.nan
            volume[window] = np.nan
            travel[window] = np.nan
        random_missing = rng.random(len(idx)) < 0.012
        speed[idx[random_missing]] = np.nan
        volume[idx[rng.random(len(idx)) < 0.012]] = np.nan
        weather_missing = idx[rng.random(len(idx)) < 0.015]
        weather_main[weather_missing] = np.nan
        temp_arr[weather_missing] = np.nan
        rain_arr[weather_missing] = np.nan
        snow_arr[weather_missing] = np.nan
        clouds_arr[weather_missing] = np.nan

    glitch = rng.random(len(df)) < 0.0015
    speed[glitch] = speed[glitch] * 2.6
    glitch_low = rng.random(len(df)) < 0.0008
    speed[glitch_low] = 0.4
    volume_glitch = rng.random(len(df)) < 0.001
    volume[volume_glitch] = volume[volume_glitch] * 2.0

    df["average_speed"] = np.round(speed, 2)
    df["traffic_volume"] = np.round(volume, 1)
    df["travel_time_min"] = np.round(travel, 2)
    df["weather_main"] = weather_main
    df["temp_c"] = np.round(temp_arr, 2)
    df["rain_1h"] = np.round(rain_arr, 3)
    df["snow_1h"] = np.round(snow_arr, 3)
    df["clouds_all"] = np.round(clouds_arr, 1)
    df["speed_ratio"] = np.where(df["average_speed"].notna(), df["average_speed"] / df["free_flow_speed"], np.nan)
    df["congestion_level"] = np.where(
        df["average_speed"].notna(), congestion_from_speed(df["average_speed"].to_numpy()), None
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_PATH, index=False)
    pd.DataFrame(ROADS).to_csv(ROADS_PATH, index=False)

    meta = {
        "seed": seed,
        "rows": int(len(df)),
        "roads": int(df["road_id"].nunique()),
        "start": str(df["timestamp"].min()),
        "end": str(df["timestamp"].max()),
        "hours": int(n),
        "calibration_source": calibration.get("source"),
        "calibration_rows": calibration.get("rows"),
        "missing_speed": int(df["average_speed"].isna().sum()),
        "missing_volume": int(df["traffic_volume"].isna().sum()),
        "missing_weather": int(df["weather_main"].isna().sum()),
        "incident_rate": round(float(df["incident"].mean()), 5),
        "weather_mix": {k: round(float(v), 4) for k, v in df["weather_main"].value_counts(normalize=True).items()},
        "notes": (
            "Simulated multi-road network calibrated to real I-94 demand/weather. "
            "Speed is derived with a BPR function. Missingness and glitches are injected."
        ),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return df


def main() -> None:
    df = generate()
    print(f"[generate] Saved {RAW_PATH} ({len(df):,} rows, {df['road_id'].nunique()} roads)")
    print(f"[generate] Window: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"[generate] Missing speed: {df['average_speed'].isna().mean():.2%}")


if __name__ == "__main__":
    main()
