"""Optional live weather for Hubballi.

The app uses a simulator by default. This module adds an optional live reading
from Open-Meteo (free, no API key). The reading is cached in memory and on disk
for ten minutes, so a page refresh does not create a new external request.

If the network is down, the last cached reading is served and marked stale. If
there is no cache at all, a clear-weather preset is returned and marked as a
fallback. The prediction model never fetches the network by itself.
"""
from __future__ import annotations

import json
import logging
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / "data" / "live_weather_cache.json"
TTL_SECONDS = 600
HUBBALLI = {"name": "Hubballi", "lat": 15.3647, "lon": 75.124, "timezone": "Asia/Kolkata"}
ENDPOINT = "https://api.open-meteo.com/v1/forecast"

logger = logging.getLogger("traffic.weather")

# WMO weather interpretation codes used by Open-Meteo.
WMO_TEXT = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

PRESET_FALLBACK = {
    "weather_main": "Clear",
    "temp_c": 28.0,
    "rain_1h": 0.0,
    "snow_1h": 0.0,
    "clouds_all": 20.0,
}


def category_from_code(code: int, precipitation: float, clouds: float) -> str:
    """Map a WMO code to the categories the model was trained on."""
    if code in (95, 96, 99):
        return "Thunderstorm"
    if code in (71, 73, 75, 77, 85, 86):
        return "Snow"
    if code in (51, 53, 55, 56, 57):
        return "Drizzle"
    if code in (61, 63, 65, 66, 67, 80, 81, 82):
        return "Rain"
    if code in (45, 48):
        return "Fog"
    if code in (1, 2, 3):
        return "Clouds"
    if precipitation > 0:
        return "Rain"
    if clouds >= 80:
        return "Clouds"
    return "Clear"


def _read_cache() -> dict | None:
    if not CACHE_PATH.exists():
        return None
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _write_cache(payload: dict) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError as exc:  # pragma: no cover - disk dependent
        logger.warning("Could not write live weather cache: %s", exc)


def _request_open_meteo() -> dict:
    params = {
        "latitude": HUBBALLI["lat"],
        "longitude": HUBBALLI["lon"],
        "current": "temperature_2m,relative_humidity_2m,precipitation,rain,cloud_cover,weather_code,wind_speed_10m",
        "timezone": HUBBALLI["timezone"],
    }
    url = f"{ENDPOINT}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": "meridian-flow-weather/1.0"})
    with urllib.request.urlopen(request, timeout=8) as response:
        return json.loads(response.read().decode("utf-8"))


def _from_payload(raw: dict, fetched_at: float) -> dict:
    current = raw.get("current", {})
    temp = float(current.get("temperature_2m", 28.0))
    rain = float(current.get("rain") or current.get("precipitation") or 0.0)
    clouds = float(current.get("cloud_cover", 0.0))
    code = int(current.get("weather_code", 0))
    weather = category_from_code(code, rain, clouds)
    return {
        "available": True,
        "source": "open-meteo",
        "stale": False,
        "fallback_reason": None,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(fetched_at)),
        "observed_at": current.get("time"),
        "location": HUBBALLI,
        "weather_main": weather,
        "temp_c": round(temp, 1),
        "rain_1h": round(rain, 2),
        "snow_1h": 0.0,
        "clouds_all": round(clouds, 0),
        "humidity": current.get("relative_humidity_2m"),
        "wind_kph": current.get("wind_speed_10m"),
        "wmo_code": code,
        "wmo_text": WMO_TEXT.get(code, "Unknown"),
        "note": (
            "Live weather for Hubballi from Open-Meteo. This is weather only: "
            "the app has no live road sensors or GPS feeds."
        ),
    }


def get_live_weather(force: bool = False) -> dict:
    """Return the cached live reading, refreshing at most every ten minutes."""
    cached = _read_cache()
    now = time.time()
    if not force and cached:
        age = now - float(cached.get("_fetched_epoch", 0))
        if age < TTL_SECONDS:
            payload = {key: value for key, value in cached.items() if not key.startswith("_")}
            payload["cache_age_seconds"] = int(age)
            return payload
    try:
        raw = _request_open_meteo()
        payload = _from_payload(raw, now)
        _write_cache({**payload, "_fetched_epoch": now})
        payload["cache_age_seconds"] = 0
        return payload
    except Exception as exc:  # pragma: no cover - network dependent
        logger.warning("Live weather fetch failed: %s", exc)
        if cached:
            payload = {key: value for key, value in cached.items() if not key.startswith("_")}
            payload["stale"] = True
            payload["available"] = True
            payload["fallback_reason"] = f"Open-Meteo unreachable ({exc}); serving the cached reading."
            payload["cache_age_seconds"] = int(now - float(cached.get("_fetched_epoch", 0)))
            return payload
        return {
            "available": False,
            "source": "preset-fallback",
            "stale": True,
            "fallback_reason": f"Open-Meteo unreachable ({exc}); using a preset weather value.",
            "fetched_at": None,
            "observed_at": None,
            "location": HUBBALLI,
            "cache_age_seconds": None,
            "humidity": None,
            "wind_kph": None,
            "wmo_code": None,
            "wmo_text": "Preset",
            "note": (
                "No live weather available. The predictor uses a preset value instead. "
                "The app has no live road sensors or GPS feeds."
            ),
            **PRESET_FALLBACK,
        }
