"""Request models for the prediction API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from data.constants import WEATHER_CATEGORIES


class PredictRequest(BaseModel):
    road_id: str = Field(..., examples=["R01"])
    target_time: str = Field(..., description="ISO timestamp, for example 2026-12-09T17:00:00", examples=["2026-12-09T17:00:00"])
    weather: str = Field("Clear", description="Weather category")
    temperature_c: float | None = Field(None, ge=-40, le=55)
    rain_1h: float | None = Field(None, ge=0, le=100)
    snow_1h: float | None = Field(None, ge=0, le=100)
    clouds_all: float | None = Field(None, ge=0, le=100)
    horizon: int = Field(1, description="Forecast horizon in hours: 1, 3 or 6")
    incident: bool = Field(False, description="Assume a reported incident near the corridor")
    incident_severity: float = Field(0.6, ge=0.0, le=1.0)
    model: Literal["xgboost", "random_forest"] = "xgboost"
    weather_source: Literal["simulated", "live"] = Field(
        "simulated",
        description="Where the weather values came from: the simulated preset or the optional live Hubballi reading.",
    )

    @field_validator("weather")
    @classmethod
    def _weather_known(cls, value: str) -> str:
        if value not in WEATHER_CATEGORIES:
            raise ValueError(f"weather must be one of {WEATHER_CATEGORIES}")
        return value

    @field_validator("horizon")
    @classmethod
    def _horizon_known(cls, value: int) -> int:
        if value not in (1, 3, 6):
            raise ValueError("horizon must be 1, 3 or 6")
        return value

    @field_validator("target_time")
    @classmethod
    def _time_parseable(cls, value: str) -> str:
        from pandas import Timestamp

        try:
            Timestamp(value)
        except Exception as exc:  # pragma: no cover - pydantic handles the message
            raise ValueError("target_time must be an ISO timestamp") from exc
        return value


class RouteEstimateRequest(BaseModel):
    """Estimate a preset or custom route from its corridor legs."""

    route_id: str | None = Field(None, description="Preset route id, for example station-navanagar")
    corridor_ids: list[str] | None = Field(None, description="Custom route corridor ids in travel order")
    target_time: str = Field(..., description="ISO timestamp for the forecast")
    weather: str = Field("Clear")
    temperature_c: float | None = Field(None, ge=-40, le=55)
    rain_1h: float | None = Field(None, ge=0, le=100)
    snow_1h: float | None = Field(None, ge=0, le=100)
    clouds_all: float | None = Field(None, ge=0, le=100)
    horizon: int = Field(1, description="Forecast horizon in hours: 1, 3 or 6")
    incident: bool = Field(False)
    incident_severity: float = Field(0.6, ge=0.0, le=1.0)
    model: Literal["xgboost", "random_forest"] = "xgboost"
    weather_source: Literal["simulated", "live"] = "simulated"

    @field_validator("weather")
    @classmethod
    def _weather_known(cls, value: str) -> str:
        if value not in WEATHER_CATEGORIES:
            raise ValueError(f"weather must be one of {WEATHER_CATEGORIES}")
        return value

    @field_validator("horizon")
    @classmethod
    def _horizon_known(cls, value: int) -> int:
        if value not in (1, 3, 6):
            raise ValueError("horizon must be 1, 3 or 6")
        return value
