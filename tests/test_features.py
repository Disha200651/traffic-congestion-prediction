"""Leakage and correctness tests for the shared feature pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.constants import CONGESTION_THRESHOLDS, ROAD_BY_ID
from ml.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_feature_frame,
    congestion_from_speed,
    make_design_matrix,
)


def make_frame(n: int = 220) -> pd.DataFrame:
    frames = []
    for road_id in ["R01", "R02"]:
        road = ROAD_BY_ID[road_id]
        ts = pd.date_range("2026-10-01", periods=n, freq="h")
        step = np.arange(n)
        speed = 60 + 5 * np.sin(step / 24 * 2 * np.pi) + step * 0.01
        volume = 1000 + 120 * np.sin(step / 24 * 2 * np.pi)
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": ts,
                    "road_id": road_id,
                    "road_name": road["name"],
                    "road_type": road["road_type"],
                    "corridor": road["corridor"],
                    "lanes": road["lanes"],
                    "speed_limit": road["speed_limit"],
                    "free_flow_speed": road["free_flow_speed"],
                    "capacity": road["capacity"],
                    "length_km": road["length_km"],
                    "weather_main": "Clear",
                    "temp_c": 18.0,
                    "rain_1h": 0.0,
                    "snow_1h": 0.0,
                    "clouds_all": 10.0,
                    "holiday_name": None,
                    "is_holiday": 0,
                    "traffic_volume": volume,
                    "average_speed": speed,
                    "travel_time_min": road["length_km"] / speed * 60,
                    "congestion_level": "Free Flow",
                    "speed_ratio": speed / road["free_flow_speed"],
                    "incident": 0,
                    "incident_severity": 0.0,
                }
            )
        )
    return pd.concat(frames, ignore_index=True).sort_values(["road_id", "timestamp"]).reset_index(drop=True)


def test_lags_and_rollings_use_only_past_values():
    df = make_frame()
    frame = build_feature_frame(df, horizon=1)
    road = frame[frame["road_id"] == "R01"].reset_index(drop=True)
    index = 10
    expected_lag1 = road.loc[index - 1, "average_speed"]
    expected_lag3 = road.loc[index - 3, "average_speed"]
    expected_roll = np.mean([road.loc[index - 1, "average_speed"], road.loc[index - 2, "average_speed"], road.loc[index - 3, "average_speed"]])
    assert road.loc[index, "speed_lag_1"] == pytest.approx(expected_lag1)
    assert road.loc[index, "speed_lag_3"] == pytest.approx(expected_lag3)
    assert road.loc[index, "speed_roll_mean_3"] == pytest.approx(expected_roll)


def test_groups_are_isolated():
    df = make_frame()
    frame = build_feature_frame(df, horizon=1)
    first_r02 = frame[frame["road_id"] == "R02"].iloc[0]
    assert pd.isna(first_r02["speed_lag_1"])


def test_future_values_do_not_leak_into_features():
    df = make_frame()
    frame = build_feature_frame(df, horizon=1)
    row = frame[(frame["road_id"] == "R01") & (frame["timestamp"] == pd.Timestamp("2026-10-03 02:00"))].iloc[0]
    changed = df.copy()
    future = (changed["road_id"] == "R01") & (changed["timestamp"] > row["timestamp"])
    changed.loc[future, "average_speed"] = changed.loc[future, "average_speed"] * 0.3
    changed.loc[future, "traffic_volume"] = changed.loc[future, "traffic_volume"] * 0.3
    changed_frame = build_feature_frame(changed, horizon=1)
    changed_row = changed_frame[(changed_frame["road_id"] == "R01") & (changed_frame["timestamp"] == row["timestamp"])].iloc[0]
    for column in NUMERIC_FEATURES:
        assert row[column] == pytest.approx(changed_row[column], nan_ok=True), column


def test_target_is_not_a_feature():
    assert "average_speed" not in NUMERIC_FEATURES
    assert "traffic_volume" not in NUMERIC_FEATURES
    assert "congestion_level" not in CATEGORICAL_FEATURES
    assert "speed_filled" not in NUMERIC_FEATURES


def test_design_matrix_is_stable_for_a_single_row():
    df = make_frame()
    frame = build_feature_frame(df, horizon=1)
    X, columns = make_design_matrix(frame)
    row = frame.tail(1)
    single, _ = make_design_matrix(row, columns)
    assert list(single.columns) == columns
    assert single.shape[0] == 1
    assert single.notna().all().all()


def test_horizon_shifts_lags_further_back():
    df = make_frame()
    frame = build_feature_frame(df, horizon=3)
    road = frame[frame["road_id"] == "R01"].reset_index(drop=True)
    index = 10
    assert road.loc[index, "speed_lag_1"] == pytest.approx(road.loc[index - 3, "average_speed"])


def test_congestion_thresholds_are_transparent():
    assert congestion_from_speed(40.0) == "Free Flow"
    assert congestion_from_speed(30.0) == "Moderate"
    assert congestion_from_speed(20.0) == "Heavy"
    assert congestion_from_speed(10.0) == "Severe"
    assert congestion_from_speed(35.0) == "Moderate"
    assert congestion_from_speed(25.0) == "Moderate"
    assert congestion_from_speed(18.0) == "Heavy"
