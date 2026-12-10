"""Street-following corridor geometry loaded from the local OSRM cache.

``scripts/build_route_geometry.py`` writes ``data/route_geometry_cache.json``.
This module reads that file once at startup and never calls a routing service,
so the map and the duration maths stay offline and repeatable. If the cache or a
single corridor is missing, the hand-checked OpenStreetMap way in
``data.constants.ROAD_PATHS`` is used instead.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from data.constants import ROAD_PATHS, ROADS

ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / "data" / "route_geometry_cache.json"


def haversine_km(a: list[float], b: list[float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, [a[0], a[1], b[0], b[1]])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371.0088 * 2 * math.asin(math.sqrt(h))


def path_km(points: list[list[float]]) -> float:
    return sum(haversine_km(points[i], points[i + 1]) for i in range(len(points) - 1))


def _segment_count(points: list[list[float]]) -> int:
    """Split a corridor into 2-6 chunks, one chunk per roughly 0.7 km of line."""
    measured = path_km(points)
    count = int(round(measured / 0.7))
    return max(2, min(6, count or 2))


def _midpoint(points: list[list[float]]) -> list[float]:
    """Point half-way along the line by distance, not by point count."""
    if not points:
        return [0.0, 0.0]
    if len(points) == 1:
        return points[0]
    total = path_km(points)
    if total <= 0:
        return points[0]
    target = total / 2.0
    walked = 0.0
    for index in range(len(points) - 1):
        start, end = points[index], points[index + 1]
        step = haversine_km(start, end)
        if walked + step >= target:
            fraction = (target - walked) / step if step else 0.0
            return [
                round(start[0] + fraction * (end[0] - start[0]), 6),
                round(start[1] + fraction * (end[1] - start[1]), 6),
            ]
        walked += step
    return points[-1]


class GeometryStore:
    """Corridor lines plus the segment splits used by route duration maths."""

    def __init__(self, cache_path: Path = CACHE_PATH) -> None:
        payload: dict = {}
        if cache_path.exists():
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = {}
        self.generated_at = payload.get("generated_at")
        self.cache_source = payload.get("source", "local-fallback")
        cached = payload.get("roads", {})
        self.roads: dict[str, dict] = {}
        for road in ROADS:
            road_id = road["road_id"]
            entry = cached.get(road_id) or {}
            points = entry.get("points") or ROAD_PATHS.get(road_id) or [
                [road["lat"], road["lon"]],
                [round(road["lat"] + 0.01, 6), round(road["lon"] + 0.01, 6)],
            ]
            points = [[float(pt[0]), float(pt[1])] for pt in points if len(pt) >= 2]
            if len(points) < 2:
                points = [[road["lat"], road["lon"]], [road["lat"] + 0.01, road["lon"] + 0.01]]
            measured = path_km(points)
            source = entry.get("source") or ("osrm-cache" if entry else "local-fallback")
            self.roads[road_id] = {
                "path": points,
                "geometry_km": round(measured, 3),
                "source": "osrm-cache" if source == "osrm" else source,
                "osrm_duration_min": entry.get("osrm_duration_min"),
                "center": _midpoint(points),
                "segments": self._segments(road, points, measured),
            }

    @staticmethod
    def _segments(road: dict, points: list[list[float]], measured: float) -> list[dict]:
        """Split the line into chunks and share the modelled corridor length.

        The OSM line is shorter than the corridor length used by the simulator,
        because the line only covers the monitored section. Each chunk gets the
        matching share of ``length_km`` so segment distances add up to the
        distance the prediction model uses.
        """
        count = _segment_count(points)
        step = max(1, (len(points) - 1) // count)
        bounds = list(range(0, len(points) - 1, step))
        if bounds[-1] != len(points) - 1:
            bounds.append(len(points) - 1)
        total = measured or 1.0
        segments = []
        for index in range(len(bounds) - 1):
            start, end = bounds[index], bounds[index + 1]
            chunk = points[start : end + 1]
            chunk_km = path_km(chunk)
            segments.append(
                {
                    "index": index,
                    "from": chunk[0],
                    "to": chunk[-1],
                    "points": len(chunk),
                    "share": round(chunk_km / total, 4),
                    "distance_km": round(float(road["length_km"]) * chunk_km / total, 3),
                }
            )
        return segments

    def for_road(self, road_id: str) -> dict:
        entry = self.roads.get(road_id)
        if entry is None:
            return {"path": [], "geometry_km": 0.0, "source": "local-fallback", "center": [], "segments": []}
        return entry

    def public(self, road_id: str) -> dict:
        entry = self.for_road(road_id)
        return {
            "path": entry["path"],
            "path_source": entry["source"],
            "geometry_km": entry["geometry_km"],
            "center": entry.get("center") or [],
            "segments": [
                {
                    "index": seg["index"],
                    "from": seg["from"],
                    "to": seg["to"],
                    "distance_km": seg["distance_km"],
                }
                for seg in entry["segments"]
            ],
        }

    def info(self) -> dict:
        return {
            "source": self.cache_source,
            "generated_at": self.generated_at,
            "corridors": len(self.roads),
            "corridors_from_osrm": sum(1 for item in self.roads.values() if item["source"] == "osrm-cache"),
            "total_geometry_km": round(sum(item["geometry_km"] for item in self.roads.values()), 2),
            "notes": (
                "Street-following lines are snapped to OpenStreetMap by OSRM and cached in "
                "data/route_geometry_cache.json. Distances come from the modelled corridor length, "
                "split across the cached line segments."
            ),
        }


def summarise(legs: list[dict]) -> dict:
    """Total route distance, speed, duration and tier from corridor legs."""
    total_distance = sum(float(leg["distance_km"]) for leg in legs)
    total_duration = sum(float(leg["duration_min"]) for leg in legs)
    avg_speed = (total_distance / total_duration) * 60.0 if total_duration > 0 else 0.0
    weighted_free_flow = (
        total_distance / sum(float(leg["distance_km"]) / max(float(leg["free_flow_speed"]), 1.0) for leg in legs)
        if legs
        else 0.0
    )
    return {
        "distance_km": round(total_distance, 2),
        "duration_min": round(total_duration, 1),
        "avg_speed": round(avg_speed, 1),
        "avg_free_flow_speed": round(weighted_free_flow, 1),
        "speed_ratio": round(avg_speed / weighted_free_flow, 4) if weighted_free_flow else 0.0,
    }
