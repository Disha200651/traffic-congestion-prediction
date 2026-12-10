"""Smoke tests for the API and inference pipeline."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["models_loaded"] is True
    assert body["roads"] == 14


def test_roads(client):
    response = client.get("/api/roads")
    assert response.status_code == 200
    body = response.json()
    assert len(body["roads"]) == 14
    assert body["network"]["rows"] > 60000


def test_predict(client):
    response = client.post(
        "/api/predict",
        json={
            "road_id": "R01",
            "target_time": "2026-12-09T12:00:00",
            "weather": "Rain",
            "horizon": 1,
            "incident": False,
            "model": "xgboost",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert 5 <= body["speed"] <= body["free_flow_speed"]
    assert body["congestion_level"] in {"Free Flow", "Moderate", "Heavy", "Severe"}
    assert body["uncertainty"]["low"] <= body["speed"] <= body["uncertainty"]["high"]
    assert len(body["forecast_curve"]) == 12
    assert len(body["probabilities"]) == 4
    assert body["factors"]
    assert body["recent_history"]
    assert "Rain" in [factor["label"] for factor in body["factors"]]
    rain_factor = next(factor for factor in body["factors"] if factor["key"] == "weather")
    assert rain_factor["delta"] >= 0, "Rain should not add speed relative to clear weather"


def test_predict_horizon_and_model(client):
    response = client.post(
        "/api/predict",
        json={
            "road_id": "R08",
            "target_time": "2026-12-09T10:00:00",
            "weather": "Clear",
            "horizon": 6,
            "model": "random_forest",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["horizon"] == 6
    assert body["model_used"] == "random_forest"
    assert body["history_rows"] > 0


def test_invalid_road_and_horizon(client):
    bad_road = client.post(
        "/api/predict",
        json={"road_id": "ZZZ", "target_time": "2026-12-09T12:00:00", "weather": "Clear", "horizon": 1},
    )
    assert bad_road.status_code == 404
    bad_horizon = client.post(
        "/api/predict",
        json={"road_id": "R01", "target_time": "2026-12-09T12:00:00", "weather": "Clear", "horizon": 2},
    )
    assert bad_horizon.status_code == 422


def test_metrics_and_analytics(client):
    metrics = client.get("/api/metrics")
    assert metrics.status_code == 200
    body = metrics.json()
    assert "xgboost" in body["models"]["1"]
    assert body["generalization"]["unseen_roads"]["held_out_roads"] == ["R03", "R08", "R12"]
    overview = client.get("/api/analytics/overview")
    assert overview.status_code == 200
    assert overview.json()["rows"] > 60000
    hourly = client.get("/api/analytics/hourly?road_id=all")
    assert hourly.status_code == 200
    assert len(hourly.json()["data"]) == 24
    timeseries = client.get("/api/analytics/timeseries?road_id=R01&days=7")
    assert timeseries.status_code == 200
    assert len(timeseries.json()["data"]) >= 7 * 24


def test_corridors(client):
    response = client.get("/api/corridors")
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"corridors", "routes", "network"}
    assert len(body["corridors"]) == 14
    assert len(body["routes"]) == 6
    for corridor in body["corridors"]:
        assert len(corridor["path"]) >= 2
        assert len(corridor["center"]) == 2
        assert corridor["road_id"].startswith("R")
    for route in body["routes"]:
        assert route["route_id"]
        assert route["name"]
        assert route["distance_km"] > 0
        assert isinstance(route["corridor_ids"], list) and route["corridor_ids"]
    assert body["network"]["rows"] > 60000


def test_geometry_paths_are_street_following(client):
    body = client.get("/api/corridors").json()
    for corridor in body["corridors"]:
        assert len(corridor["path"]) >= 10, corridor["road_id"]
        assert corridor["path_source"] in {"osrm-cache", "local-fallback"}
        assert corridor["geometry_km"] > 0
        assert corridor["segments"], corridor["road_id"]
        total = sum(segment["distance_km"] for segment in corridor["segments"])
        assert total == pytest.approx(corridor["length_km"], rel=0.05)
    geometry = client.get("/api/geometry").json()
    assert geometry["corridors"] == 14
    assert geometry["corridors_from_osrm"] >= 12


def test_route_estimate(client):
    response = client.post(
        "/api/routes/estimate",
        json={
            "route_id": "station-navanagar",
            "target_time": "2026-12-09T10:00:00",
            "weather": "Clear",
            "horizon": 1,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["legs"]) == 3
    assert body["segments"] and len(body["segments"]) >= len(body["legs"])
    legs_distance = sum(leg["distance_km"] for leg in body["legs"])
    legs_duration = sum(leg["duration_min"] for leg in body["legs"])
    assert body["distance_km"] == pytest.approx(legs_distance, abs=0.05)
    assert body["duration_min"] == pytest.approx(legs_duration, abs=0.3)
    assert body["avg_speed"] > 0
    assert body["congestion_level"] in {"Free Flow", "Moderate", "Heavy", "Severe"}
    for leg in body["legs"]:
        assert leg["duration_min"] > 0
        assert sum(seg["distance_km"] for seg in leg["segments"]) == pytest.approx(leg["distance_km"], abs=0.06)

    custom = client.post(
        "/api/routes/estimate",
        json={"corridor_ids": ["R01", "R12"], "target_time": "2026-12-09T10:00:00", "horizon": 3},
    )
    assert custom.status_code == 200, custom.text
    assert [leg["road_id"] for leg in custom.json()["legs"]] == ["R01", "R12"]
    missing = client.post(
        "/api/routes/estimate",
        json={"route_id": "nope", "target_time": "2026-12-09T10:00:00", "horizon": 1},
    )
    assert missing.status_code == 404


def test_metrics_rolling_and_rationale(client):
    rolling = client.get("/api/metrics/rolling")
    assert rolling.status_code == 200
    body = rolling.json()
    assert "1" in body["rolling"]
    assert len(body["rolling"]["1"]["folds"]) >= 3
    assert body["rolling"]["1"]["summary"]["mae"]["mean"] > 0
    assert body["class_imbalance"]["baseline"]["per_class"]
    assert body["threshold_tuning"]["selected"]["severe"] < body["threshold_tuning"]["selected"]["heavy"]
    metrics = client.get("/api/metrics").json()
    assert metrics["served_model_rationale"]["per_horizon"]
    assert metrics["generalization"]["rolling"]["1"]["folds"]


def test_live_weather_endpoint(client):
    response = client.get("/api/weather/live")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["location"]["name"] == "Hubballi"
    assert body["weather_main"] in {
        "Clear", "Clouds", "Mist", "Haze", "Fog", "Drizzle", "Rain", "Snow", "Thunderstorm", "Smoke", "Squall",
    }
    assert isinstance(body["available"], bool)
    assert "no live road sensors" in body["note"].lower()


def test_predict_weather_source(client):
    response = client.post(
        "/api/predict",
        json={
            "road_id": "R05",
            "target_time": "2026-12-09T09:00:00",
            "weather": "Clouds",
            "horizon": 1,
            "weather_source": "live",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["weather_source"] == "live"
    assert "live" in body["weather_note"].lower()
    assert any("no live road sensors" in note for note in body["data_notes"])


def test_analytics_summary(client):
    response = client.get("/api/analytics")
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"overview", "status", "roads", "hourly", "daily", "weather", "heatmap", "calibration", "figures"}
    assert body["overview"]["rows"] > 60000
    assert len(body["status"]) == 14
    assert len(body["figures"]) == 10
