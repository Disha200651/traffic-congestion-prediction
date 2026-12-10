"""Download the real UCI Metro Interstate Traffic Volume dataset.

The dataset has 48,204 hourly observations from 2012 to 2018 with weather and
traffic volume. It is used to calibrate the simulated multi-road network.
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent / "raw"
CSV_GZ = RAW_DIR / "Metro_Interstate_Traffic_Volume.csv.gz"
URL = "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip"
REQUIRED_COLUMNS = {
    "date_time", "traffic_volume", "weather_main", "temp", "rain_1h",
    "snow_1h", "clouds_all",
}


def _validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Real dataset is missing columns: {sorted(missing)}")
    df = df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"])
    df = df.sort_values("date_time").reset_index(drop=True)
    if len(df) < 1000:
        raise ValueError(f"Real dataset is too small: {len(df)} rows")
    return df


def load_real() -> pd.DataFrame | None:
    """Load the cached real dataset, or return None when it is absent."""
    if not CSV_GZ.exists():
        return None
    try:
        return _validate(pd.read_csv(CSV_GZ))
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[data] Could not read cached real dataset: {exc}", file=sys.stderr)
        return None


def download(force: bool = False) -> pd.DataFrame | None:
    """Download and cache the real dataset. Returns None on network failure."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if CSV_GZ.exists() and not force:
        cached = load_real()
        if cached is not None:
            print(f"[data] Using cached real dataset: {CSV_GZ} ({len(cached):,} rows)")
            return cached

    print(f"[data] Downloading {URL}")
    try:
        req = Request(URL, headers={"User-Agent": "traffic-congestion-lab/1.0"})
        with urlopen(req, timeout=120) as response:
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = [n for n in archive.namelist() if n.endswith(".csv.gz")]
            if not names:
                raise ValueError("No .csv.gz file inside the archive")
            CSV_GZ.write_bytes(archive.read(names[0]))
        df = _validate(pd.read_csv(CSV_GZ))
        print(
            f"[data] Saved real dataset: {CSV_GZ} ({len(df):,} rows, "
            f"{df['date_time'].min()} to {df['date_time'].max()})"
        )
        return df
    except Exception as exc:
        print(f"[data] Real dataset download failed: {exc}", file=sys.stderr)
        print("[data] The pipeline will use built-in calibration defaults.", file=sys.stderr)
        return None


def main() -> None:
    df = download(force="--force" in sys.argv)
    if df is None:
        raise SystemExit(1)
    print(df[["date_time", "traffic_volume", "weather_main", "temp"]].head(3).to_string(index=False))


if __name__ == "__main__":
    main()
