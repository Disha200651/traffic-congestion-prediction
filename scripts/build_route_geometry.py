"""Build street-following corridor geometry from OSRM and cache it locally.

Run once from the project root:

    python scripts/build_route_geometry.py

The script sends the hand-checked waypoints in ``data.constants.ROAD_PATHS`` to
the public OSRM demo router. OSRM snaps each corridor to the real street
network and returns a dense ``[lat, lon]`` line. The result is stored in
``data/route_geometry_cache.json`` so the API and the map read it from disk on
every request. No routing call happens at runtime.

If OSRM is unreachable, or a route is implausible, the existing cache is kept.
If there is no cache at all, ``ROAD_PATHS`` is used as the offline fallback.
"""
from __future__ import annotations

import json
import math
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.constants import ROAD_PATHS  # noqa: E402

CACHE = ROOT / "data" / "route_geometry_cache.json"
GEOJSON = ROOT / "data" / "route_geometry.geojson"
OSRM = "https://router.project-osrm.org/route/v1/driving/{coords}"
MAX_DETOUR = 2.5  # reject a snapped route that is much longer than the waypoints


def haversine_km(a: list[float], b: list[float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, [a[0], a[1], b[0], b[1]])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371.0088 * 2 * math.asin(math.sqrt(h))


def path_km(points: list[list[float]]) -> float:
    return sum(haversine_km(points[i], points[i + 1]) for i in range(len(points) - 1))


def request_osrm(points: list[list[float]]) -> dict | None:
    coords = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in points)
    url = OSRM.format(coords=coords) + "?overview=full&geometries=geojson&steps=false&annotations=distance"
    request = urllib.request.Request(url, headers={"User-Agent": "meridian-flow-geometry/1.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if payload.get("code") == "Ok" and payload.get("routes"):
                return payload["routes"][0]
            print(f"  OSRM returned {payload.get('code')}", file=sys.stderr)
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"  OSRM attempt {attempt + 1} failed: {exc}", file=sys.stderr)
            time.sleep(1.5 * (attempt + 1))
    return None


def build_road(road_id: str, waypoints: list[list[float]]) -> dict | None:
    straight = path_km(waypoints)
    route = request_osrm(waypoints)
    if route is None:
        return None
    snapped = [[round(lat, 6), round(lon, 6)] for lon, lat in route["geometry"]["coordinates"]]
    snapped = [pt for i, pt in enumerate(snapped) if i == 0 or pt != snapped[i - 1]]
    if len(snapped) < 2:
        return None
    distance_km = float(route.get("distance", 0.0)) / 1000.0
    if straight > 0 and distance_km > straight * MAX_DETOUR:
        print(f"  {road_id}: rejected, {distance_km:.2f} km vs {straight:.2f} km waypoints", file=sys.stderr)
        return None
    return {
        "points": snapped,
        "distance_km": round(distance_km, 3),
        "waypoint_km": round(straight, 3),
        "osrm_duration_min": round(float(route.get("duration", 0.0)) / 60.0, 2),
        "source": "osrm",
        "waypoints": len(waypoints),
    }


def load_cache() -> dict:
    if CACHE.exists():
        try:
            return json.loads(CACHE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"roads": {}}


def fallback_entry(road_id: str, points: list[list[float]]) -> dict:
    clean = [[round(lat, 6), round(lon, 6)] for lat, lon in points]
    return {
        "points": clean,
        "distance_km": round(path_km(points), 3),
        "waypoint_km": round(path_km(points), 3),
        "osrm_duration_min": None,
        "source": "local-fallback",
        "waypoints": len(points),
    }


def to_geojson(roads: dict, generated_at: str) -> dict:
    features = []
    for road_id, entry in roads.items():
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "road_id": road_id,
                    "distance_km": entry.get("distance_km"),
                    "source": entry.get("source"),
                    "points": len(entry.get("points", [])),
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[lon, lat] for lat, lon in entry.get("points", [])],
                },
            }
        )
    return {
        "type": "FeatureCollection",
        "properties": {"generated_at": generated_at, "generator": "scripts/build_route_geometry.py"},
        "features": features,
    }


def main() -> int:
    cache = load_cache()
    roads = dict(cache.get("roads", {}))
    print(f"Building street-following geometry for {len(ROAD_PATHS)} corridors with OSRM.")
    built = 0
    for road_id, waypoints in ROAD_PATHS.items():
        print(f"[{road_id}] {len(waypoints)} waypoints")
        entry = build_road(road_id, waypoints)
        if entry:
            roads[road_id] = entry
            built += 1
            print(f"  ok: {len(entry['points'])} points, {entry['distance_km']:.2f} km")
        else:
            if road_id not in roads:
                roads[road_id] = fallback_entry(road_id, waypoints)
                print(f"  fallback: {roads[road_id]['distance_km']:.2f} km from waypoints")
            else:
                print("  kept previous cache entry")
    generated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload = {
        "generated_at": generated_at,
        "source": "osrm" if built == len(ROAD_PATHS) else "mixed",
        "router": "https://router.project-osrm.org",
        "notes": "Lat/lon points snapped to the OpenStreetMap street network. Cached locally; no runtime routing.",
        "roads": roads,
    }
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    GEOJSON.write_text(json.dumps(to_geojson(roads, generated_at), indent=2), encoding="utf-8")
    print(f"Wrote {len(roads)} corridors to {CACHE} and {GEOJSON}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
