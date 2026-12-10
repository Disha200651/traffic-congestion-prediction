"""One-command data preparation.

Steps:
1. Download the real UCI I-94 dataset (unless --skip-download).
2. Calibrate the simulated network from real hourly demand and weather.
3. Generate 30 weeks of hourly observations for 14 corridors.
4. Audit missingness and clean the data without target leakage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from data.audit import AUDIT_PATH, CLEAN_PATH, CLEANING_PATH, audit_missingness, clean
from data.calibrate import build_calibration, save_calibration
from data.constants import SEED
from data.download_real import download
from data.generate import META_PATH, RAW_PATH, generate

PROCESSED_DIR = Path(__file__).resolve().parent / "processed"
INFO_PATH = PROCESSED_DIR / "dataset_info.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the traffic dataset")
    parser.add_argument("--skip-download", action="store_true", help="Use cached real data or defaults")
    parser.add_argument("--force-download", action="store_true", help="Re-download the real dataset")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    real = None if args.skip_download else download(force=args.force_download)
    calibration = build_calibration(real)
    save_calibration(calibration)
    print(f"[prepare] Calibration: {calibration['source']} ({calibration.get('rows', 0):,} rows)")

    raw = generate(calibration, seed=args.seed)
    print(f"[prepare] Generated {len(raw):,} rows for {raw['road_id'].nunique()} roads")

    audit = audit_missingness(raw)
    AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    cleaned, report = clean(raw)
    cleaned.to_csv(CLEAN_PATH, index=False)
    CLEANING_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    info = {
        "rows": int(len(cleaned)),
        "roads": int(cleaned["road_id"].nunique()),
        "start": str(cleaned["timestamp"].min()),
        "end": str(cleaned["timestamp"].max()),
        "calibration_source": calibration["source"],
        "calibration_rows": calibration.get("rows", 0),
        "defaults_used": calibration.get("defaults_used", False),
        "missing_speed_pct": round(float(raw["average_speed"].isna().mean()), 6),
        "missing_volume_pct": round(float(raw["traffic_volume"].isna().mean()), 6),
        "missing_weather_pct": round(float(raw["weather_main"].isna().mean()), 6),
        "observed_speed_rows": report["speed_observed_rows"],
        "outliers_removed": report["outliers_removed"],
        "weather_imputed_rows": report["weather_imputed_rows"],
        "files": {
            "raw": str(RAW_PATH),
            "clean": str(CLEAN_PATH),
            "audit": str(AUDIT_PATH),
            "cleaning": str(CLEANING_PATH),
            "generation": str(META_PATH),
        },
    }
    INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[prepare] Saved {CLEAN_PATH} ({len(cleaned):,} rows)")
    print(f"[prepare] Missing speed before cleaning: {info['missing_speed_pct']:.2%}")
    print(f"[prepare] Dataset info: {INFO_PATH}")


if __name__ == "__main__":
    main()
