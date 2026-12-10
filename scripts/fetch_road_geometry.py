"""Fetch and cache OpenStreetMap road geometry for the Hubballi corridors.

Run from the project root:

    python scripts/fetch_road_geometry.py

The script tries a few public Overpass endpoints. If all of them fail, it uses
the committed cache at data/road_geometry_cache.json, so the app still runs
offline. It writes a GeoJSON file at data/road_geometry.geojson that can be
inspected or reused by the map.
"""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "road_geometry_cache.json"
GEOJSON = ROOT / "data" / "road_geometry.geojson"

BBOX = (15.32, 75.08, 15.41, 75.18)  # south, west, north, east
ENDPOINTS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]
QUERY = (
    "[out:json][timeout:60];"
    "("
    'way["highway"]["name"]({s},{w},{n},{e});'
    'way["highway"]["ref"~"NH48|NH67|NH52|SH73"]({s},{w},{n},{e});'
    ");"
    "out geom;"
).format(s=BBOX[0], w=BBOX[1], n=BBOX[2], e=BBOX[3])


def fetch() -> dict | None:
    data = urllib.parse.urlencode({"data": QUERY}).encode("ascii")
    for url in ENDPOINTS:
        try:
            request = urllib.request.Request(url, data=data, method="POST")
            with urllib.request.urlopen(request, timeout=45) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if isinstance(payload, dict) and "elements" in payload:
                return payload
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"Overpass fetch failed via {url}: {exc}", file=sys.stderr)
    return None


def load_cache() -> dict:
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    return {"elements": []}


def to_geojson(cache: dict) -> dict:
    features = []
    for element in cache.get("elements", []):
        geometry = element.get("geometry")
        if not geometry:
            continue
        coords = [[point["lon"], point["lat"]] for point in geometry]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "osm_id": element.get("id"),
                    **(element.get("tags") or {}),
                },
                "geometry": {"type": "LineString", "coordinates": coords},
            }
        )
    return {"type": "FeatureCollection", "features": features}


def main() -> int:
    payload = fetch()
    if payload is not None:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Fetched {len(payload.get('elements', []))} ways from Overpass; cache updated.")
    else:
        print("All Overpass endpoints failed; using cached geometry.")
    cache = load_cache()
    geojson = to_geojson(cache)
    GEOJSON.parent.mkdir(parents=True, exist_ok=True)
    GEOJSON.write_text(json.dumps(geojson, indent=2), encoding="utf-8")
    print(f"Wrote {len(geojson['features'])} road features to {GEOJSON}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY