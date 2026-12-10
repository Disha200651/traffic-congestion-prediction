"""Model loading and inference.

The backend imports the exact feature functions used in training. It loads the
models and feature schema once at startup, then answers requests from memory.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from backend.geometry import GeometryStore, summarise
from data.constants import (
    CLASS_NAMES,
    CONGESTION_THRESHOLDS,
    ROAD_BY_ID,
    ROAD_PATHS,
    ROADS,
    ROUTE_DEFINITIONS,
    WEATHER_DEFAULTS,
)
from ml.config import ARTIFACT_DIR, DATA_DIR, HORIZONS, MODEL_DIR, PRIMARY_HORIZON
from ml.features import (
    COLD_START_PREFIXES,
    build_feature_frame,
    congestion_from_speed,
    fill_features,
    make_design_matrix,
)

logger = logging.getLogger("traffic.inference")

HISTORY_COLUMNS = [
    "timestamp", "road_id", "road_name", "road_type", "corridor", "lanes",
    "speed_limit", "free_flow_speed", "capacity", "length_km", "weather_main",
    "temp_c", "rain_1h", "snow_1h", "clouds_all", "holiday_name", "is_holiday",
    "traffic_volume", "average_speed", "travel_time_min", "congestion_level",
    "speed_ratio", "incident", "incident_severity", "speed_filled",
    "volume_filled", "congestion_filled",
]


def _json(path: Path, default=None):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


class TrafficPredictor:
    def __init__(self) -> None:
        self.analytics = _json(ARTIFACT_DIR / "analytics.json", {})
        self.metrics = _json(ARTIFACT_DIR / "metrics.json", {})
        self.dataset_info = _json(DATA_DIR / "dataset_info.json", {})
        self.calibration = _json(DATA_DIR / "calibration.json", {})
        self.missingness = _json(DATA_DIR / "missingness.json", {})
        self.cleaning = _json(DATA_DIR / "cleaning_report.json", {})

        clean_path = DATA_DIR / "traffic_clean2.csv"
        if not clean_path.exists():
            raise FileNotFoundError(f"Missing {clean_path}. Run python -m data.prepare.")
        history = pd.read_csv(clean_path, parse_dates=["timestamp"])
        history = history.sort_values(["road_id", "timestamp"]).reset_index(drop=True)
        self.history = {road_id: group.reset_index(drop=True) for road_id, group in history.groupby("road_id")}
        self.dataset_start = history["timestamp"].min()
        self.dataset_end = history["timestamp"].max()

        self.schemas: dict[int, dict] = {}
        self.models: dict[int, dict] = {}
        for horizon in HORIZONS:
            schema_path = ARTIFACT_DIR / f"schema_h{horizon}.json"
            if not schema_path.exists():
                raise FileNotFoundError(f"Missing {schema_path}. Run python -m ml.train.")
            self.schemas[horizon] = _json(schema_path)
            self.models[horizon] = {
                "xgboost": {
                    "reg": joblib.load(MODEL_DIR / f"xgb_reg_h{horizon}.joblib"),
                    "clf": joblib.load(MODEL_DIR / f"xgb_clf_h{horizon}.joblib"),
                },
                "random_forest": {
                    "reg": joblib.load(MODEL_DIR / f"rf_reg_h{horizon}.joblib"),
                    "clf": joblib.load(MODEL_DIR / f"rf_clf_h{horizon}.joblib"),
                },
            }
        self.roads = {road["road_id"]: road for road in ROADS}
        self.geometry = GeometryStore()
        self.road_status = {item["road_id"]: item for item in self.analytics.get("status", [])}
        logger.info(
            "Loaded models for horizons %s, %s history rows and %s cached geometries",
            HORIZONS, len(history), len(self.geometry.roads),
        )

    # ------------------------------------------------------------------ helpers
    def _road(self, road_id: str) -> dict:
        if road_id not in self.roads:
            raise KeyError(f"Unknown road_id: {road_id}")
        return self.roads[road_id]

    def _road_public(self, road: dict) -> dict:
        """Add cached map geometry without changing the model feature values."""
        geometry = self.geometry.public(road["road_id"])
        path = geometry["path"]
        center = geometry.get("center") or [road["lat"], road["lon"]]
        return {
            **road,
            "path": path,
            "path_source": geometry["path_source"],
            "geometry_km": geometry["geometry_km"],
            "segments": geometry["segments"],
            "center": center,
            "sensor_point": [road["lat"], road["lon"]],
        }

    def corridors(self) -> dict:
        """Return corridors with display paths and the sample route definitions."""
        corridors = []
        for road in ROADS:
            item = self._road_public(road)
            item.update(self.road_status.get(road["road_id"], {}))
            corridors.append(item)
        routes = []
        for route in ROUTE_DEFINITIONS:
            item = dict(route)
            item["distance_km"] = round(
                sum(float(self.roads[cid]["length_km"]) for cid in route["corridor_ids"]), 1
            )
            routes.append(item)
        return {"corridors": corridors, "routes": routes, "network": self.analytics.get("overview", {})}

    def _weather_inputs(self, weather: str, temperature_c, rain_1h, snow_1h, clouds_all) -> dict:
        defaults = WEATHER_DEFAULTS[weather]
        return {
            "weather_main": weather,
            "temp_c": float(temperature_c if temperature_c is not None else defaults["temp_c"]),
            "rain_1h": float(rain_1h if rain_1h is not None else defaults["rain_1h"]),
            "snow_1h": float(snow_1h if snow_1h is not None else defaults["snow_1h"]),
            "clouds_all": float(clouds_all if clouds_all is not None else defaults["clouds_all"]),
        }

    def _target_row(self, road_id: str, target_time: pd.Timestamp, weather: dict, incident: bool, severity: float) -> pd.DataFrame:
        road = self._road(road_id)
        row = {
            "timestamp": target_time,
            "road_id": road_id,
            "road_name": road["name"],
            "road_type": road["road_type"],
            "corridor": road["corridor"],
            "lanes": road["lanes"],
            "speed_limit": road["speed_limit"],
            "free_flow_speed": road["free_flow_speed"],
            "capacity": road["capacity"],
            "length_km": road["length_km"],
            "weather_main": weather["weather_main"],
            "temp_c": weather["temp_c"],
            "rain_1h": weather["rain_1h"],
            "snow_1h": weather["snow_1h"],
            "clouds_all": weather["clouds_all"],
            "holiday_name": None,
            "is_holiday": 0,
            "traffic_volume": np.nan,
            "average_speed": np.nan,
            "travel_time_min": np.nan,
            "congestion_level": None,
            "speed_ratio": np.nan,
            "incident": int(incident),
            "incident_severity": float(severity) if incident else 0.0,
            "speed_filled": np.nan,
            "volume_filled": np.nan,
            "congestion_filled": None,
        }
        return pd.DataFrame([row], columns=HISTORY_COLUMNS)

    def _history_frame(self, road_id: str, cutoff: pd.Timestamp) -> pd.DataFrame:
        road_df = self.history[road_id]
        subset = road_df[road_df["timestamp"] <= cutoff].tail(240)
        return subset[HISTORY_COLUMNS].copy()

    def _build(self, road_id: str, target_time: pd.Timestamp, weather: dict, horizon: int, incident: bool, severity: float):
        cutoff = target_time - pd.Timedelta(hours=horizon)
        extrapolated = target_time > self.dataset_end
        if extrapolated:
            cutoff = min(cutoff, self.dataset_end)
        history = self._history_frame(road_id, cutoff)
        target = self._target_row(road_id, target_time, weather, incident, severity)
        combined = pd.concat([history, target], ignore_index=True)
        frame = build_feature_frame(combined, horizon)
        target_frame = frame.tail(1).copy()
        schema = self.schemas[horizon]
        X, _ = make_design_matrix(target_frame, schema["columns"])
        X = fill_features(X, target_frame, schema["fallback"])
        cold_start = len(history) < 2
        return {
            "X": X,
            "target_frame": target_frame,
            "history": history,
            "cutoff": cutoff,
            "extrapolated": extrapolated,
            "cold_start": cold_start,
            "schema": schema,
        }

    def _predict_speed(self, X: pd.DataFrame, road: dict, horizon: int, model_name: str, cold_start: bool, extrapolated: bool):
        bundle = self.models[horizon][model_name]
        speed = float(bundle["reg"].predict(X)[0])
        speed = float(np.clip(speed, 5.0, road["free_flow_speed"]))
        raw_proba = bundle["clf"].predict_proba(X)[0]
        proba = np.zeros(len(CLASS_NAMES), dtype=float)
        for idx, cls in enumerate(bundle["clf"].classes_):
            proba[int(cls)] = float(raw_proba[idx])
        sigma = float(self.schemas[horizon]["residual_std"].get(model_name, 5.0))
        if cold_start:
            sigma *= 1.5
        if extrapolated:
            sigma *= 1.25
        low = max(5.0, speed - 1.645 * sigma)
        high = min(road["free_flow_speed"] * 1.05, speed + 1.645 * sigma)
        rel = sigma / max(speed, 1.0)
        max_prob = float(proba.max())
        if cold_start:
            confidence = "low"
        elif rel < 0.08 and max_prob >= 0.55:
            confidence = "high"
        elif rel < 0.16 and max_prob >= 0.35:
            confidence = "medium"
        else:
            confidence = "low"
        if extrapolated and confidence == "high":
            confidence = "medium"
        return {
            "speed": round(speed, 1),
            "sigma": round(sigma, 2),
            "low": round(low, 1),
            "high": round(high, 1),
            "confidence": confidence,
            "probabilities": proba,
            "classifier_top": CLASS_NAMES[int(np.argmax(proba))],
            "congestion": congestion_from_speed(speed),
        }

    def _rebuild(self, target_frame: pd.DataFrame, schema: dict) -> pd.DataFrame:
        X, _ = make_design_matrix(target_frame, schema["columns"])
        return fill_features(X, target_frame, schema["fallback"])

    def _counterfactual(self, target_frame: pd.DataFrame, schema: dict, road: dict, horizon: int, model_name: str, kind: str, cold_start: bool, extrapolated: bool) -> float:
        cf = target_frame.copy()
        if kind == "weather":
            cf["weather_main"] = "Clear"
            cf["temp_c"] = 18.0
            cf["rain_1h"] = 0.0
            cf["snow_1h"] = 0.0
            cf["clouds_all"] = 10.0
            cf["is_precip"] = 0
            cf["is_adverse"] = 0
            cf["weather_severity"] = 0
        elif kind == "time":
            cf["hour"] = 12
            cf["day_of_week"] = 2
            cf["is_weekend"] = 0
            cf["is_rush_am"] = 0
            cf["is_rush_pm"] = 0
            cf["is_night"] = 0
            cf["is_holiday"] = 0
            cf["hour_sin"] = 0.0
            cf["hour_cos"] = -1.0
            cf["dow_sin"] = float(np.sin(2 * np.pi * 2 / 7))
            cf["dow_cos"] = float(np.cos(2 * np.pi * 2 / 7))
        elif kind == "history":
            road_id = str(cf.iloc[0]["road_id"])
            road_type = str(cf.iloc[0]["road_type"])
            by_road = schema["fallback"].get("by_road", {}).get(road_id, {})
            by_type = schema["fallback"].get("by_road_type", {}).get(road_type, {})
            global_med = schema["fallback"].get("global", {})
            for col in cf.columns:
                if col.startswith(COLD_START_PREFIXES):
                    cf[col] = by_road.get(col, by_type.get(col, global_med.get(col, 0.0)))
            cf["incident_lag_1"] = 0
        elif kind == "incident":
            cf["incident"] = 0
            cf["incident_severity"] = 0.0
            cf["incident_lag_1"] = 0
        X_cf = self._rebuild(cf, schema)
        return self._predict_speed(X_cf, road, horizon, model_name, cold_start, extrapolated)["speed"]

    def _explain(self, target_frame: pd.DataFrame, schema: dict, road: dict, horizon: int, model_name: str, base: dict, cold_start: bool, extrapolated: bool, weather: dict, incident: bool, latest_speed, typical_speed) -> tuple[list[dict], str]:
        """One-at-a-time counterfactuals.

        A positive delta means that the current condition lowers speed relative
        to a neutral value. The UI renders positive deltas as a speed reduction.
        """
        factors = []
        weather_delta = self._counterfactual(target_frame, schema, road, horizon, model_name, "weather", cold_start, extrapolated) - base["speed"]
        time_delta = self._counterfactual(target_frame, schema, road, horizon, model_name, "time", cold_start, extrapolated) - base["speed"]
        history_delta = self._counterfactual(target_frame, schema, road, horizon, model_name, "history", cold_start, extrapolated) - base["speed"]
        incident_delta = self._counterfactual(target_frame, schema, road, horizon, model_name, "incident", cold_start, extrapolated) - base["speed"]

        hour = int(target_frame.iloc[0]["hour"])
        rush_am = bool(target_frame.iloc[0]["is_rush_am"])
        rush_pm = bool(target_frame.iloc[0]["is_rush_pm"])
        time_label = "Morning peak" if rush_am else ("Evening peak" if rush_pm else "Off-peak hour")

        if weather_delta > 0.5:
            weather_text = f"{weather['weather_main']} conditions reduce the expected speed by {weather_delta:.1f} km/h."
        elif weather_delta < -0.5:
            weather_text = f"{weather['weather_main']} conditions are associated with {abs(weather_delta):.1f} km/h faster traffic than clear weather."
        else:
            weather_text = "Weather has little effect on this forecast."

        if time_delta > 0.5:
            time_text = f"The {time_label.lower()} at {hour:02d}:00 reduces the expected speed by {time_delta:.1f} km/h."
        elif time_delta < -0.5:
            time_text = f"The {time_label.lower()} is associated with {abs(time_delta):.1f} km/h faster traffic than midday."
        else:
            time_text = "The time of day has little effect on this forecast."

        if history_delta > 0.5:
            history_text = f"Recent traffic is slower than the road's typical pattern and reduces the expected speed by {history_delta:.1f} km/h."
        elif history_delta < -0.5:
            history_text = f"Recent traffic is faster than typical and adds {abs(history_delta):.1f} km/h."
        else:
            history_text = "Recent traffic is close to the road's typical pattern."

        factors.append({
            "key": "weather",
            "label": weather["weather_main"],
            "delta": round(weather_delta, 1),
            "direction": "reduces" if weather_delta > 0.5 else ("adds" if weather_delta < -0.5 else "neutral"),
            "text": weather_text,
        })
        factors.append({
            "key": "time",
            "label": time_label,
            "delta": round(time_delta, 1),
            "direction": "reduces" if time_delta > 0.5 else ("adds" if time_delta < -0.5 else "neutral"),
            "text": time_text,
        })
        factors.append({
            "key": "history",
            "label": "Recent traffic",
            "delta": round(history_delta, 1),
            "direction": "reduces" if history_delta > 0.5 else ("adds" if history_delta < -0.5 else "neutral"),
            "text": history_text,
        })
        if incident:
            if incident_delta > 0.5:
                incident_text = f"A reported incident reduces the expected speed by {incident_delta:.1f} km/h."
            elif incident_delta < -0.5:
                incident_text = f"The reported incident is associated with {abs(incident_delta):.1f} km/h faster traffic."
            else:
                incident_text = "The reported incident has little effect on this forecast."
            factors.append({
                "key": "incident",
                "label": "Reported incident",
                "delta": round(incident_delta, 1),
                "direction": "reduces" if incident_delta > 0.5 else ("adds" if incident_delta < -0.5 else "neutral"),
                "text": incident_text,
            })
        else:
            factors.append({
                "key": "incident",
                "label": "No incident",
                "delta": 0.0,
                "direction": "neutral",
                "text": "No incident is reported for this scenario.",
            })

        factors.sort(key=lambda item: abs(item["delta"]), reverse=True)
        reducing = [f["label"] for f in factors if f["delta"] > 1.0]
        if base["congestion"] == "Free Flow":
            summary = "Free flow is likely."
        else:
            summary = f"{base['congestion']} congestion is expected."
        if reducing:
            summary += " Main factors: " + ", ".join(reducing[:3]) + "."
        elif base["congestion"] == "Free Flow":
            summary += " Conditions are close to normal."
        else:
            summary += " No single factor dominates."
        if latest_speed is not None and typical_speed is not None:
            gap = latest_speed - typical_speed
            if gap < -3:
                summary += f" The latest reading is {abs(gap):.0f} km/h below the typical value for this hour."
            elif gap > 3:
                summary += f" The latest reading is {gap:.0f} km/h above the typical value for this hour."
        return factors, summary

    def _split_label(self, target_time: pd.Timestamp, schema: dict) -> str:
        cutoffs = schema.get("cutoffs", {})
        train_end = pd.Timestamp(cutoffs.get("train_end")) if cutoffs.get("train_end") else None
        val_end = pd.Timestamp(cutoffs.get("val_end")) if cutoffs.get("val_end") else None
        if target_time > self.dataset_end:
            return "future scenario (extrapolated)"
        if train_end is not None and target_time <= train_end:
            return "training period (historical replay)"
        if val_end is not None and target_time <= val_end:
            return "validation period"
        return "held-out test period"

    def _recent(self, road_id: str, cutoff: pd.Timestamp) -> tuple[list[dict], dict | None, float | None]:
        history = self._history_frame(road_id, cutoff).tail(24)
        if history.empty:
            return [], None, None
        rows = []
        for row in history.itertuples():
            rows.append({
                "timestamp": str(row.timestamp),
                "speed": None if pd.isna(row.speed_filled) else round(float(row.speed_filled), 1),
                "volume": None if pd.isna(row.volume_filled) else round(float(row.volume_filled), 0),
                "congestion": row.congestion_filled,
            })
        latest = history.iloc[-1]
        latest_speed = None if pd.isna(latest["speed_filled"]) else round(float(latest["speed_filled"]), 1)
        latest_hour = int(latest["timestamp"].hour)
        typical = None
        hourly = self.analytics.get("hourly", {}).get(road_id, [])
        for item in hourly:
            if int(item["hour"]) == latest_hour:
                typical = item["speed"]
                break
        return rows, ({"timestamp": str(latest["timestamp"]), "speed": latest_speed} if latest_speed is not None else None), typical

    def _forecast_curve(self, road_id: str, target_time: pd.Timestamp, weather: dict, horizon: int, incident: bool, severity: float, model_name: str) -> list[dict]:
        road = self._road(road_id)
        curve = []
        for offset in range(12):
            point_time = target_time + pd.Timedelta(hours=offset)
            built = self._build(road_id, point_time, weather, horizon, incident, severity)
            pred = self._predict_speed(built["X"], road, horizon, model_name, built["cold_start"], built["extrapolated"])
            curve.append({
                "timestamp": str(point_time),
                "speed": pred["speed"],
                "low": pred["low"],
                "high": pred["high"],
                "congestion": pred["congestion"],
            })
        return curve

    # ------------------------------------------------------------------- public
    def predict(self, request) -> dict:
        road = self._road(request.road_id)
        target_time = pd.Timestamp(request.target_time)
        if target_time.tzinfo is not None:
            target_time = target_time.tz_convert(None)
        if target_time < self.dataset_start:
            raise ValueError(f"target_time is before the dataset start ({self.dataset_start})")
        weather = self._weather_inputs(request.weather, request.temperature_c, request.rain_1h, request.snow_1h, request.clouds_all)
        horizon = int(request.horizon)
        model_name = request.model
        built = self._build(request.road_id, target_time, weather, horizon, request.incident, request.incident_severity)
        base = self._predict_speed(built["X"], road, horizon, model_name, built["cold_start"], built["extrapolated"])
        recent, latest, typical = self._recent(request.road_id, built["cutoff"])
        factors, summary = self._explain(
            built["target_frame"], built["schema"], road, horizon, model_name, base,
            built["cold_start"], built["extrapolated"], weather, request.incident,
            latest["speed"] if latest else None, typical,
        )
        curve = self._forecast_curve(
            request.road_id, target_time, weather, horizon, request.incident,
            request.incident_severity, model_name,
        )
        split_label = self._split_label(target_time, built["schema"])
        notes = [
            f"History used: {len(built['history'])} hourly observations up to {built['cutoff']}.",
            f"Forecast horizon: {horizon} hour(s). The model uses observations up to {horizon} hour(s) before the target.",
            f"Evaluation split: {split_label}.",
        ]
        if built["cold_start"]:
            notes.append("Cold start: no recent sensor history. Road-type medians fill the lag features and the interval is widened.")
        if built["extrapolated"]:
            notes.append("Extrapolated scenario: the target time is after the dataset window. The latest available history is used.")
        notes.append("The served model is trained on 70% of the timeline, validated on 15% and tested on the final 15%.")
        notes.append(
            "Speeds, volumes and congestion tiers are simulated from 70,560 hourly rows across 14 Hubballi "
            "corridors, calibrated on real I-94 data. There are no live road sensors or GPS feeds."
        )
        if request.weather_source == "live":
            notes.append("Weather values came from the optional live Hubballi reading (Open-Meteo).")

        probabilities = [
            {"class": name, "probability": round(float(base["probabilities"][i]), 4)}
            for i, name in enumerate(CLASS_NAMES)
        ]
        return {
            "road_id": request.road_id,
            "road_name": road["name"],
            "road": {**self._road_public(road), "status": self.road_status.get(request.road_id)},
            "target_time": str(target_time),
            "feature_cutoff": str(built["cutoff"]),
            "horizon": horizon,
            "model_used": model_name,
            "model_label": "XGBoost" if model_name == "xgboost" else "Random Forest",
            "speed": base["speed"],
            "speed_unit": "km/h",
            "congestion_level": base["congestion"],
            "congestion_thresholds": CONGESTION_THRESHOLDS,
            "free_flow_speed": road["free_flow_speed"],
            "speed_ratio": round(base["speed"] / road["free_flow_speed"], 4),
            "travel_time_min": round(road["length_km"] / max(base["speed"], 1.0) * 60.0, 1),
            "confidence": base["confidence"],
            "uncertainty": {
                "sigma": base["sigma"],
                "low": base["low"],
                "high": base["high"],
                "method": "90% interval from held-out residual standard deviation",
            },
            "probabilities": probabilities,
            "classifier_top": base["classifier_top"],
            "classifier_agrees": base["classifier_top"] == base["congestion"],
            "explanation": summary,
            "factors": factors,
            "forecast_curve": curve,
            "recent_history": recent,
            "latest_observation": latest,
            "typical_speed": typical,
            "recent_slowdown": None if (latest is None or typical is None) else round(latest["speed"] - typical, 1),
            "weather": weather,
            "weather_source": request.weather_source,
            "weather_note": (
                "Live weather for Hubballi from Open-Meteo. Traffic values remain simulated."
                if request.weather_source == "live"
                else "Simulated weather preset. Enable Live weather to use the current Hubballi reading."
            ),
            "incident": bool(request.incident),
            "incident_severity": float(request.incident_severity) if request.incident else 0.0,
            "cold_start": built["cold_start"],
            "extrapolated": built["extrapolated"],
            "history_rows": int(len(built["history"])),
            "split_label": split_label,
            "data_notes": notes,
            "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        }

    def route_estimate(self, request) -> dict:
        """Sum segment distance and predicted speed across the route legs."""
        from backend.schemas import PredictRequest

        route = None
        if request.route_id:
            route = next((item for item in ROUTE_DEFINITIONS if item["route_id"] == request.route_id), None)
            if route is None:
                raise KeyError(f"Unknown route_id: {request.route_id}")
            corridor_ids = list(route["corridor_ids"])
        else:
            corridor_ids = list(request.corridor_ids or [])
        if not corridor_ids:
            raise ValueError("Provide a route_id or a non-empty corridor_ids list")
        for road_id in corridor_ids:
            self._road(road_id)

        payload = request.model_dump(exclude={"route_id", "corridor_ids"})
        legs: list[dict] = []
        segments: list[dict] = []
        for road_id in corridor_ids:
            road = self._road(road_id)
            prediction = self.predict(PredictRequest(road_id=road_id, **payload))
            geometry = self.geometry.for_road(road_id)
            leg_distance = float(road["length_km"])
            leg_duration = float(prediction["travel_time_min"])
            leg_segments = []
            for segment in geometry["segments"]:
                share = float(segment["share"])
                item = {
                    "road_id": road_id,
                    "index": segment["index"],
                    "from": segment["from"],
                    "to": segment["to"],
                    "distance_km": round(leg_distance * share, 2),
                    "duration_min": round(leg_duration * share, 2),
                    "speed": prediction["speed"],
                    "congestion_level": prediction["congestion_level"],
                }
                leg_segments.append(item)
                segments.append(item)
            legs.append(
                {
                    "road_id": road_id,
                    "name": road["name"],
                    "distance_km": round(leg_distance, 1),
                    "geometry_km": geometry["geometry_km"],
                    "path_source": geometry["source"],
                    "speed": prediction["speed"],
                    "free_flow_speed": road["free_flow_speed"],
                    "speed_ratio": prediction["speed_ratio"],
                    "congestion_level": prediction["congestion_level"],
                    "duration_min": round(leg_duration, 1),
                    "segments": leg_segments,
                }
            )

        summary = summarise(legs)
        tier = congestion_from_speed(summary["avg_speed"])
        worst = max(legs, key=lambda leg: ["Free Flow", "Moderate", "Heavy", "Severe"].index(leg["congestion_level"]))
        return {
            "route": route or {
                "route_id": "custom",
                "name": "Custom route",
                "description": "Route built from the selected corridors.",
                "corridor_ids": corridor_ids,
                "color": "#7c3aed",
            },
            "corridor_ids": corridor_ids,
            "target_time": str(pd.Timestamp(request.target_time)),
            "horizon": int(request.horizon),
            "model_used": request.model,
            "weather_source": request.weather_source,
            "distance_km": summary["distance_km"],
            "duration_min": summary["duration_min"],
            "avg_speed": summary["avg_speed"],
            "avg_free_flow_speed": summary["avg_free_flow_speed"],
            "speed_ratio": summary["speed_ratio"],
            "congestion_level": str(tier),
            "worst_leg": {
                "road_id": worst["road_id"],
                "name": worst["name"],
                "congestion_level": worst["congestion_level"],
                "speed": worst["speed"],
            },
            "legs": legs,
            "segments": segments,
            "method": (
                "Each corridor leg uses its cached street-following line, split into segments. "
                "Leg duration is distance / predicted speed. Route totals sum the segments."
            ),
            "notes": [
                "Distance uses the modelled corridor length split by the cached line geometry.",
                "Predicted speeds come from the selected model and horizon, not from live sensors.",
            ],
        }

    def timeseries(self, road_id: str, days: int = 14) -> list[dict]:
        end = self.dataset_end
        start = end - pd.Timedelta(days=days)
        if road_id == "all":
            frames = []
            for group in self.history.values():
                frames.append(group[group["timestamp"] >= start])
            subset = pd.concat(frames, ignore_index=True)
            grouped = subset.groupby("timestamp")
            out = []
            for ts, group in grouped:
                out.append({
                    "timestamp": str(ts),
                    "speed": round(float(group["speed_filled"].mean()), 1),
                    "volume": round(float(group["volume_filled"].sum()), 0),
                    "congestion_risk": round(float(group["congestion_filled"].isin(["Heavy", "Severe"]).mean()), 4),
                })
            return out
        if road_id not in self.history:
            raise KeyError(f"Unknown road_id: {road_id}")
        subset = self.history[road_id]
        subset = subset[subset["timestamp"] >= start]
        return [
            {
                "timestamp": str(row.timestamp),
                "speed": None if pd.isna(row.speed_filled) else round(float(row.speed_filled), 1),
                "volume": None if pd.isna(row.volume_filled) else round(float(row.volume_filled), 0),
                "congestion": row.congestion_filled,
            }
            for row in subset.itertuples()
        ]

    def road_detail(self, road_id: str) -> dict:
        road = self._road(road_id)
        analytics = self.analytics
        return {
            "road": {**self._road_public(road), "status": self.road_status.get(road_id)},
            "hourly": analytics.get("hourly", {}).get(road_id, []),
            "daily": analytics.get("daily", {}).get(road_id, []),
            "weather": analytics.get("weather", {}).get(road_id, []),
            "heatmap": analytics.get("heatmap", {}).get(road_id, []),
            "timeseries": self.timeseries(road_id, 14),
        }

    def health(self) -> dict:
        return {
            "status": "ok",
            "models_loaded": True,
            "horizons": HORIZONS,
            "primary_horizon": PRIMARY_HORIZON,
            "roads": len(self.roads),
            "history_rows": int(sum(len(group) for group in self.history.values())),
            "dataset_start": str(self.dataset_start),
            "dataset_end": str(self.dataset_end),
            "geometry": self.geometry.info(),
            "weather_mode": "simulated default, optional live Open-Meteo",
        }
