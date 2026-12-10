"""FastAPI application for the traffic congestion lab."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.inference import TrafficPredictor
from backend.schemas import PredictRequest, RouteEstimateRequest
from backend.weather import get_live_weather
from data.constants import CLASS_NAMES, CONGESTION_THRESHOLDS
from ml.config import ARTIFACT_DIR, HORIZONS, PRIMARY_HORIZON, ROOT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("traffic.api")

FRONTEND_DIST = ROOT / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.predictor = TrafficPredictor()
        logger.info("Predictor ready")
    except Exception as exc:
        app.state.predictor = None
        app.state.startup_error = str(exc)
        logger.error("Predictor failed to load: %s", exc)
    yield


app = FastAPI(
    title="Meridian Flow Traffic API",
    description="Traffic congestion prediction, analytics and model evaluation.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if ARTIFACT_DIR.exists():
    app.mount("/artifacts", StaticFiles(directory=ARTIFACT_DIR), name="artifacts")


def _predictor() -> TrafficPredictor:
    predictor = getattr(app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Models are not loaded. Run `python -m data.prepare` and `python -m ml.train`, then restart the API.",
        )
    return predictor


@app.get("/api/health")
def health():
    predictor = getattr(app.state, "predictor", None)
    if predictor is None:
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "models_loaded": False, "error": getattr(app.state, "startup_error", "unknown")},
        )
    return predictor.health()


@app.get("/api/roads")
def roads():
    predictor = _predictor()
    data = predictor.corridors()
    return {"roads": data["corridors"], "network": data["network"]}


@app.get("/api/corridors")
def corridors():
    """Corridors with map paths, latest status and sample route definitions."""
    return _predictor().corridors()


@app.get("/api/roads/{road_id}")
def road_detail(road_id: str):
    predictor = _predictor()
    try:
        return predictor.road_detail(road_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/predict")
def predict(request: PredictRequest):
    predictor = _predictor()
    try:
        return predictor.predict(request)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


@app.post("/api/routes/estimate")
def route_estimate(request: RouteEstimateRequest):
    """Total distance, average speed, congestion tier and duration for a route."""
    predictor = _predictor()
    try:
        return predictor.route_estimate(request)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/geometry")
def geometry_info():
    return _predictor().geometry.info()


@app.get("/api/weather/live")
def weather_live(refresh: bool = Query(False, description="Skip the ten-minute cache")):
    """Optional live weather for Hubballi. Cached, with an offline fallback."""
    return get_live_weather(force=refresh)


@app.get("/api/analytics")
def analytics_summary():
    """One payload with the dashboard analytics, status and figure metadata."""
    data = _predictor().analytics
    return {
        "overview": data.get("overview", {}),
        "status": data.get("status", []),
        "roads": data.get("roads", []),
        "hourly": data.get("hourly", {}),
        "daily": data.get("daily", {}),
        "weather": data.get("weather", {}),
        "heatmap": data.get("heatmap", {}),
        "calibration": data.get("calibration", {}),
        "figures": data.get("figures", []),
    }


@app.get("/api/analytics/overview")
def analytics_overview():
    return _predictor().analytics.get("overview", {})


@app.get("/api/analytics/status")
def analytics_status():
    return {"status": _predictor().analytics.get("status", [])}


@app.get("/api/analytics/hourly")
def analytics_hourly(road_id: str = Query("all")):
    data = _predictor().analytics.get("hourly", {})
    if road_id not in data:
        raise HTTPException(status_code=404, detail=f"No hourly data for {road_id}")
    return {"road_id": road_id, "data": data[road_id]}


@app.get("/api/analytics/daily")
def analytics_daily(road_id: str = Query("all")):
    data = _predictor().analytics.get("daily", {})
    if road_id not in data:
        raise HTTPException(status_code=404, detail=f"No daily data for {road_id}")
    return {"road_id": road_id, "data": data[road_id]}


@app.get("/api/analytics/weather")
def analytics_weather(road_id: str = Query("all")):
    data = _predictor().analytics.get("weather", {})
    if road_id not in data:
        raise HTTPException(status_code=404, detail=f"No weather data for {road_id}")
    return {"road_id": road_id, "data": data[road_id]}


@app.get("/api/analytics/heatmap")
def analytics_heatmap(road_id: str = Query("all")):
    data = _predictor().analytics.get("heatmap", {})
    if road_id not in data:
        raise HTTPException(status_code=404, detail=f"No heatmap data for {road_id}")
    return {"road_id": road_id, "data": data[road_id]}


@app.get("/api/analytics/timeseries")
def analytics_timeseries(road_id: str = Query("all"), days: int = Query(14, ge=1, le=60)):
    predictor = _predictor()
    try:
        return {"road_id": road_id, "days": days, "data": predictor.timeseries(road_id, days)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/analytics/calibration")
def analytics_calibration():
    return _predictor().analytics.get("calibration", {})


@app.get("/api/metrics")
def metrics():
    predictor = _predictor()
    payload = dict(predictor.metrics)
    payload["calibration"] = predictor.analytics.get("calibration", payload.get("calibration", {}))
    return payload


@app.get("/api/metrics/generalization")
def metrics_generalization():
    return _predictor().metrics.get("generalization", {})


@app.get("/api/metrics/rolling")
def metrics_rolling():
    """Expanding-window (rolling-origin) validation results per horizon."""
    generalization = _predictor().metrics.get("generalization", {})
    return {
        "rolling": generalization.get("rolling", {}),
        "class_imbalance": generalization.get("class_imbalance", {}),
        "threshold_tuning": generalization.get("threshold_tuning", {}),
    }


@app.get("/api/metrics/feature-importance")
def metrics_feature_importance():
    return _predictor().metrics.get("diagnostics", {}).get("feature_importance", {})


@app.get("/api/metrics/residuals")
def metrics_residuals():
    return {"residuals": _predictor().metrics.get("diagnostics", {}).get("residuals", [])}


@app.get("/api/metrics/confusion")
def metrics_confusion(model: str = Query("xgboost"), horizon: int = Query(PRIMARY_HORIZON)):
    predictor = _predictor()
    if horizon not in HORIZONS:
        raise HTTPException(status_code=422, detail=f"horizon must be one of {HORIZONS}")
    models = predictor.metrics.get("models", {}).get(str(horizon), {})
    if model not in models:
        raise HTTPException(status_code=404, detail=f"No metrics for model {model}")
    return {
        "model": model,
        "horizon": horizon,
        "classes": CLASS_NAMES,
        "thresholds": CONGESTION_THRESHOLDS,
        "confusion_matrix": models[model]["classification"]["confusion_matrix"],
        "per_class": models[model]["classification"]["per_class"],
    }


@app.get("/api/model-info")
def model_info():
    predictor = _predictor()
    metrics = predictor.metrics
    return {
        "dataset": predictor.dataset_info,
        "calibration": predictor.analytics.get("calibration", predictor.calibration),
        "training": metrics.get("training", {}),
        "classes": CLASS_NAMES,
        "thresholds": CONGESTION_THRESHOLDS,
        "horizons": HORIZONS,
        "primary_horizon": PRIMARY_HORIZON,
        "figures": predictor.analytics.get("figures", []),
        "latest_timestamp": str(predictor.dataset_end),
        "dataset_start": str(predictor.dataset_start),
        "served_model": "XGBoost (primary), Random Forest (comparison)",
        "feature_count": metrics.get("training", {}).get("features"),
        "served_model_rationale": metrics.get("served_model_rationale", {}),
        "geometry": predictor.geometry.info(),
        "data_mode": {
            "traffic": "simulated and calibrated (70,560 hourly rows, 14 corridors)",
            "weather": "simulated preset by default, optional live Open-Meteo reading",
            "sensors": "none - no live road sensors or GPS feeds",
        },
    }


@app.get("/api/figures")
def figures():
    return {"figures": _predictor().analytics.get("figures", [])}


@app.get("/api/missingness")
def missingness():
    return _predictor().missingness


@app.get("/api/cleaning")
def cleaning():
    return _predictor().cleaning


# Serve the built frontend when it exists. The dev server uses Vite instead.
if FRONTEND_DIST.exists():
    assets = FRONTEND_DIST / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        if full_path.startswith(("api/", "artifacts/")):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
