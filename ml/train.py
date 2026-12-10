"""Train, evaluate and serialize the traffic models.

Models per horizon:
* Random Forest regressor + classifier
* XGBoost regressor + classifier
* Harmonic Ridge (time-series seasonality, no lags)
* AR-Lag Ridge (time-series autoregression)
* Seasonal Naive (same hour last week)

Generalization experiments:
* Seen time: random row split.
* Unseen time: chronological test period.
* Unseen roads: 3 held-out corridors, with warm history and cold start.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from data.constants import CLASS_NAMES, CLASS_TO_INT, CONGESTION_THRESHOLDS
from ml.config import (
    ARTIFACT_DIR,
    DATA_DIR,
    FIGURE_DIR,
    HELD_OUT_ROADS,
    HORIZONS,
    MODEL_DIR,
    PRIMARY_HORIZON,
    RANDOM_STATE,
    TRAIN_FRACTION,
    VAL_FRACTION,
)
from ml.features import (
    CALENDAR_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    ROAD_FEATURES,
    WEATHER_FEATURES,
    build_feature_frame,
    cold_start_frame,
    compute_fallback,
    congestion_from_speed,
    fill_features,
    make_design_matrix,
    split_random,
    split_time,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

METRICS_PATH = ARTIFACT_DIR / "metrics.json"
SCHEMA_PATH = ARTIFACT_DIR / "feature_schema.json"
SPATIAL_SCHEMA_PATH = ARTIFACT_DIR / "feature_schema_spatial.json"


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6))) * 100)
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "mape": round(mape, 3),
        "n": int(len(y_true)),
    }


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_NAMES, zero_division=0
    )
    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)
    result = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, labels=CLASS_NAMES, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, labels=CLASS_NAMES, average="weighted", zero_division=0)), 4),
        "precision_macro": round(float(np.mean(precision)), 4),
        "recall_macro": round(float(np.mean(recall)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.astype(int).tolist(),
        "n": int(len(y_true)),
    }
    if y_proba is not None:
        try:
            result["log_loss"] = round(float(log_loss(y_true, y_proba, labels=CLASS_NAMES)), 4)
        except Exception:
            result["log_loss"] = None
    return result


def aggregate_importance(columns: list[str], values: np.ndarray) -> list[dict]:
    aggregated: dict[str, float] = {}
    for column, value in zip(columns, values):
        base = column.split("__")[0] if "__" in column else column
        aggregated[base] = aggregated.get(base, 0.0) + float(value)
    total = sum(aggregated.values()) or 1.0
    ordered = sorted(aggregated.items(), key=lambda item: item[1], reverse=True)
    return [{"feature": key, "importance": round(value / total, 5)} for key, value in ordered[:25]]


def _valid_targets(frame: pd.DataFrame) -> pd.Series:
    return frame["average_speed"].notna() & frame["congestion_level"].notna()


def _fit_tabular(
    X_train: pd.DataFrame,
    y_reg_train: np.ndarray,
    y_cls_train: np.ndarray,
    X_val: pd.DataFrame,
    y_reg_val: np.ndarray,
    y_cls_val: np.ndarray,
) -> dict:
    models = {}
    models["rf_reg"] = RandomForestRegressor(
        n_estimators=160,
        max_depth=18,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=2,
        random_state=RANDOM_STATE,
    )
    models["rf_clf"] = RandomForestClassifier(
        n_estimators=160,
        max_depth=18,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=2,
        random_state=RANDOM_STATE,
    )
    models["xgb_reg"] = XGBRegressor(
        n_estimators=350,
        max_depth=7,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.85,
        min_child_weight=3,
        reg_lambda=1.0,
        tree_method="hist",
        objective="reg:squarederror",
        n_jobs=2,
        random_state=RANDOM_STATE,
    )
    models["xgb_clf"] = XGBClassifier(
        n_estimators=350,
        max_depth=7,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.85,
        min_child_weight=3,
        reg_lambda=1.0,
        tree_method="hist",
        objective="multi:softprob",
        num_class=len(CLASS_NAMES),
        eval_metric="mlogloss",
        n_jobs=2,
        random_state=RANDOM_STATE,
    )
    models["rf_reg"].fit(X_train, y_reg_train)
    models["rf_clf"].fit(X_train, y_cls_train)
    models["xgb_reg"].fit(X_train, y_reg_train)
    models["xgb_clf"].fit(X_train, y_cls_train)
    return models


def _fit_ts_models(
    X_train: pd.DataFrame,
    y_reg_train: np.ndarray,
    X_val: pd.DataFrame,
    y_reg_val: np.ndarray,
    columns: list[str],
    spatial: bool,
) -> dict:
    harmonic_columns = [
        c for c in columns
        if c in CALENDAR_FEATURES + WEATHER_FEATURES + ROAD_FEATURES
        or c.startswith(("road_type__", "weather_main__"))
        or (not spatial and c.startswith(("road_id__", "corridor__")))
    ]
    harmonic = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    harmonic.fit(X_train[harmonic_columns], y_reg_train)
    ar = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=2.0))])
    ar.fit(X_train, y_reg_train)
    return {"harmonic": harmonic, "ar": ar, "harmonic_columns": harmonic_columns}


def _evaluate_model(
    name: str,
    y_reg_true: np.ndarray,
    y_reg_pred: np.ndarray,
    y_cls_true: np.ndarray,
    y_cls_pred: np.ndarray,
    y_proba: np.ndarray | None,
    free_flow: np.ndarray,
    columns: list[str],
    importances: np.ndarray | None,
) -> dict:
    y_reg_pred = np.clip(y_reg_pred, 5.0, np.maximum(free_flow, 5.0))
    result = {
        "regression": regression_metrics(y_reg_true, y_reg_pred),
        "classification": classification_metrics(y_cls_true, y_cls_pred, y_proba),
        "residual_std": round(float(np.std(np.asarray(y_reg_true) - y_reg_pred, ddof=1)), 4),
    }
    if importances is not None:
        result["feature_importance"] = aggregate_importance(columns, importances)
    return result


def _threshold_predictions(pred_speed: np.ndarray, free_flow: np.ndarray) -> np.ndarray:
    return congestion_from_speed(np.asarray(pred_speed), np.asarray(free_flow))


def _test_payload(frame: pd.DataFrame, mask: pd.Series, pred: np.ndarray, limit: int = 1200) -> list[dict]:
    subset = frame.loc[mask, ["timestamp", "road_id", "weather_main", "hour", "average_speed", "congestion_level"]].copy()
    subset["predicted"] = pred
    subset["residual"] = subset["average_speed"] - subset["predicted"]
    subset = subset.dropna(subset=["average_speed"])
    if len(subset) > limit:
        subset = subset.sample(limit, random_state=RANDOM_STATE)
    return [
        {
            "timestamp": str(row.timestamp),
            "road_id": row.road_id,
            "weather": row.weather_main,
            "hour": int(row.hour),
            "actual": round(float(row.average_speed), 2),
            "predicted": round(float(row.predicted), 2),
            "residual": round(float(row.residual), 2),
            "congestion": row.congestion_level,
        }
        for row in subset.itertuples()
    ]


def _per_road_metrics(frame: pd.DataFrame, mask: pd.Series, pred: np.ndarray, cls_pred: np.ndarray) -> dict:
    subset = frame.loc[mask, ["road_id", "average_speed", "congestion_level"]].copy()
    subset["predicted"] = pred
    subset["cls_pred"] = cls_pred
    subset = subset.dropna(subset=["average_speed", "congestion_level"])
    out = {}
    for road_id, group in subset.groupby("road_id"):
        reg = regression_metrics(group["average_speed"], group["predicted"])
        cls = classification_metrics(group["congestion_level"], group["cls_pred"])
        out[str(road_id)] = {
            "mae": reg["mae"],
            "rmse": reg["rmse"],
            "r2": reg["r2"],
            "f1_macro": cls["f1_macro"],
            "f1_weighted": cls["f1_weighted"],
            "n": reg["n"],
        }
    return out


def train_horizon(df: pd.DataFrame, horizon: int) -> tuple[dict, dict]:
    started = time.time()
    frame = build_feature_frame(df, horizon)
    train_mask, val_mask, test_mask, cutoffs = split_time(frame, TRAIN_FRACTION, VAL_FRACTION)
    X_all, columns = make_design_matrix(frame)
    fallback = compute_fallback(frame, columns, train_mask)
    X_all = fill_features(X_all, frame, fallback)

    valid = _valid_targets(frame)
    train_idx = train_mask & valid
    val_idx = val_mask & valid
    test_idx = test_mask & valid

    X_train, X_val, X_test = X_all[train_idx], X_all[val_idx], X_all[test_idx]
    y_reg_train = frame.loc[train_idx, "average_speed"].to_numpy(dtype=float)
    y_reg_val = frame.loc[val_idx, "average_speed"].to_numpy(dtype=float)
    y_reg_test = frame.loc[test_idx, "average_speed"].to_numpy(dtype=float)
    y_cls_train = frame.loc[train_idx, "congestion_level"].map(CLASS_TO_INT).to_numpy(dtype=int)
    y_cls_val = frame.loc[val_idx, "congestion_level"].map(CLASS_TO_INT).to_numpy(dtype=int)
    y_cls_test = frame.loc[test_idx, "congestion_level"].map(CLASS_TO_INT).to_numpy(dtype=int)
    y_cls_test_names = np.array(CLASS_NAMES)[y_cls_test]
    free_flow_test = frame.loc[test_idx, "free_flow_speed"].to_numpy(dtype=float)

    tabular = _fit_tabular(X_train, y_reg_train, y_cls_train, X_val, y_reg_val, y_cls_val)
    ts_models = _fit_ts_models(X_train, y_reg_train, X_val, y_reg_val, columns, spatial=False)

    predictions = {
        "xgboost": (tabular["xgb_reg"].predict(X_test), tabular["xgb_clf"].predict(X_test), tabular["xgb_clf"].predict_proba(X_test)),
        "random_forest": (tabular["rf_reg"].predict(X_test), tabular["rf_clf"].predict(X_test), tabular["rf_clf"].predict_proba(X_test)),
        "harmonic_ridge": (ts_models["harmonic"].predict(X_test[ts_models["harmonic_columns"]]), None, None),
        "ar_ridge": (ts_models["ar"].predict(X_test), None, None),
    }
    seasonal = frame.loc[test_idx, "seasonal_naive"].to_numpy(dtype=float)
    seasonal_pred = np.where(np.isfinite(seasonal), seasonal, np.nanmedian(y_reg_train))
    predictions["seasonal_naive"] = (seasonal_pred, None, None)

    importances = {
        "xgboost": tabular["xgb_reg"].feature_importances_,
        "random_forest": tabular["rf_reg"].feature_importances_,
    }
    results = {}
    for name, (reg_pred, cls_pred, proba) in predictions.items():
        if cls_pred is None:
            cls_pred_names = _threshold_predictions(reg_pred, free_flow_test)
        else:
            cls_pred_names = np.array(CLASS_NAMES)[cls_pred]
        results[name] = _evaluate_model(
            name,
            y_reg_test,
            reg_pred,
            y_cls_test_names,
            cls_pred_names,
            proba,
            free_flow_test,
            columns,
            importances.get(name),
        )
        results[name]["model_label"] = {
            "xgboost": "XGBoost",
            "random_forest": "Random Forest",
            "harmonic_ridge": "Harmonic Ridge (TS)",
            "ar_ridge": "AR-Lag Ridge (TS)",
            "seasonal_naive": "Seasonal Naive (TS)",
        }[name]

    # Save the served models and the exact feature schema.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(tabular["xgb_reg"], MODEL_DIR / f"xgb_reg_h{horizon}.joblib")
    joblib.dump(tabular["xgb_clf"], MODEL_DIR / f"xgb_clf_h{horizon}.joblib")
    joblib.dump(tabular["rf_reg"], MODEL_DIR / f"rf_reg_h{horizon}.joblib")
    joblib.dump(tabular["rf_clf"], MODEL_DIR / f"rf_clf_h{horizon}.joblib")
    joblib.dump(ts_models["harmonic"], MODEL_DIR / f"harmonic_h{horizon}.joblib")
    joblib.dump(ts_models["ar"], MODEL_DIR / f"ar_h{horizon}.joblib")

    schema = {
        "horizon": horizon,
        "columns": columns,
        "fallback": fallback,
        "classes": CLASS_NAMES,
        "thresholds": CONGESTION_THRESHOLDS,
        "cutoffs": cutoffs,
        "n_train": int(train_idx.sum()),
        "n_val": int(val_idx.sum()),
        "n_test": int(test_idx.sum()),
        "residual_std": {name: results[name]["residual_std"] for name in results},
        "model_labels": {name: results[name]["model_label"] for name in results},
        "severe": _severe_note(results["xgboost"]["classification"]["per_class"], horizon),
    }
    (ARTIFACT_DIR / f"schema_h{horizon}.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    if horizon == PRIMARY_HORIZON:
        SCHEMA_PATH.write_text(json.dumps({"columns": columns, "fallback": fallback}, indent=2), encoding="utf-8")
        xgb_pred = predictions["xgboost"][0]
        xgb_cls = np.array(CLASS_NAMES)[predictions["xgboost"][1]]
        results["_diagnostics"] = {
            "residuals": _test_payload(frame, test_idx, xgb_pred),
            "per_road": _per_road_metrics(frame, test_idx, xgb_pred, xgb_cls),
            "feature_importance": {
                "xgboost": results["xgboost"]["feature_importance"],
                "random_forest": results["random_forest"]["feature_importance"],
            },
        }

    results["severe_note"] = _severe_note(results["xgboost"]["classification"]["per_class"], horizon)
    results["_meta"] = {
        "horizon": horizon,
        "cutoffs": cutoffs,
        "n_train": int(train_idx.sum()),
        "n_val": int(val_idx.sum()),
        "n_test": int(test_idx.sum()),
        "n_features": len(columns),
        "seconds": round(time.time() - started, 1),
    }
    print(
        f"[train] h={horizon}: XGB MAE={results['xgboost']['regression']['mae']:.2f} "
        f"R2={results['xgboost']['regression']['r2']:.3f} "
        f"F1w={results['xgboost']['classification']['f1_weighted']:.3f} "
        f"({results['_meta']['seconds']}s)"
    )
    return results, schema


def train_random_split(df: pd.DataFrame, horizon: int = PRIMARY_HORIZON) -> dict:
    frame = build_feature_frame(df, horizon)
    train_mask, _, test_mask = split_random(frame, RANDOM_STATE)
    X_all, columns = make_design_matrix(frame)
    fallback = compute_fallback(frame, columns, train_mask)
    X_all = fill_features(X_all, frame, fallback)
    valid = _valid_targets(frame)
    train_idx = train_mask & valid
    test_idx = test_mask & valid

    X_train, X_test = X_all[train_idx], X_all[test_idx]
    y_reg_train = frame.loc[train_idx, "average_speed"].to_numpy(dtype=float)
    y_reg_test = frame.loc[test_idx, "average_speed"].to_numpy(dtype=float)
    y_cls_train = frame.loc[train_idx, "congestion_level"].map(CLASS_TO_INT).to_numpy(dtype=int)
    y_cls_test = frame.loc[test_idx, "congestion_level"].map(CLASS_TO_INT).to_numpy(dtype=int)
    y_cls_test_names = np.array(CLASS_NAMES)[y_cls_test]
    free_flow = frame.loc[test_idx, "free_flow_speed"].to_numpy(dtype=float)

    models = _fit_tabular(X_train, y_reg_train, y_cls_train, X_test, y_reg_test, y_cls_test)
    out = {}
    for key, reg_key, clf_key in [
        ("xgboost", "xgb_reg", "xgb_clf"),
        ("random_forest", "rf_reg", "rf_clf"),
    ]:
        reg_pred = models[reg_key].predict(X_test)
        cls_pred = models[clf_key].predict(X_test)
        proba = models[clf_key].predict_proba(X_test)
        out[key] = _evaluate_model(
            key,
            y_reg_test,
            reg_pred,
            y_cls_test_names,
            np.array(CLASS_NAMES)[cls_pred],
            proba,
            free_flow,
            columns,
            models[reg_key].feature_importances_,
        )
        out[key]["model_label"] = "XGBoost" if key == "xgboost" else "Random Forest"
    out["_meta"] = {"split": "random 70/15/15", "n_train": int(train_idx.sum()), "n_test": int(test_idx.sum())}
    print(f"[generalize] seen-time random split: XGB MAE={out['xgboost']['regression']['mae']:.2f}")
    return out


def train_spatial(df: pd.DataFrame, horizon: int = PRIMARY_HORIZON) -> dict:
    frame = build_feature_frame(df, horizon)
    train_mask, val_mask, test_mask, cutoffs = split_time(frame, TRAIN_FRACTION, VAL_FRACTION)
    X_all, columns = make_design_matrix(frame, spatial=True)
    fallback = compute_fallback(frame, columns, train_mask & ~frame["road_id"].isin(HELD_OUT_ROADS))
    X_all = fill_features(X_all, frame, fallback)

    valid = _valid_targets(frame)
    train_roads = ~frame["road_id"].isin(HELD_OUT_ROADS)
    held_out = frame["road_id"].isin(HELD_OUT_ROADS)

    train_idx = train_mask & train_roads & valid
    val_idx = val_mask & train_roads & valid
    test_idx = test_mask & held_out & valid
    seen_time_idx = train_mask & held_out & valid

    X_train, X_val, X_test = X_all[train_idx], X_all[val_idx], X_all[test_idx]
    y_reg_train = frame.loc[train_idx, "average_speed"].to_numpy(dtype=float)
    y_reg_val = frame.loc[val_idx, "average_speed"].to_numpy(dtype=float)
    y_reg_test = frame.loc[test_idx, "average_speed"].to_numpy(dtype=float)
    y_cls_train = frame.loc[train_idx, "congestion_level"].map(CLASS_TO_INT).to_numpy(dtype=int)
    y_cls_val = frame.loc[val_idx, "congestion_level"].map(CLASS_TO_INT).to_numpy(dtype=int)
    y_cls_test = frame.loc[test_idx, "congestion_level"].map(CLASS_TO_INT).to_numpy(dtype=int)
    y_cls_test_names = np.array(CLASS_NAMES)[y_cls_test]
    free_flow = frame.loc[test_idx, "free_flow_speed"].to_numpy(dtype=float)

    models = _fit_tabular(X_train, y_reg_train, y_cls_train, X_val, y_reg_val, y_cls_val)

    # Cold start: remove all history-derived values, then fill from road-type medians.
    cold_frame = cold_start_frame(frame)
    X_cold_all, _ = make_design_matrix(cold_frame, columns, spatial=True)
    X_cold_all = fill_features(X_cold_all, cold_frame, fallback)
    X_cold_test = X_cold_all[test_idx]

    warm = {}
    cold = {}
    seen_time = {}
    for key, reg_key, clf_key in [
        ("xgboost", "xgb_reg", "xgb_clf"),
        ("random_forest", "rf_reg", "rf_clf"),
    ]:
        reg_pred = models[reg_key].predict(X_test)
        cls_pred = models[clf_key].predict(X_test)
        warm[key] = _evaluate_model(
            key, y_reg_test, reg_pred, y_cls_test_names, np.array(CLASS_NAMES)[cls_pred],
            models[clf_key].predict_proba(X_test), free_flow, columns,
            models[reg_key].feature_importances_,
        )
        warm[key]["model_label"] = "XGBoost" if key == "xgboost" else "Random Forest"

        cold_pred = models[reg_key].predict(X_cold_test)
        cold_cls = models[clf_key].predict(X_cold_test)
        cold[key] = _evaluate_model(
            key, y_reg_test, cold_pred, y_cls_test_names, np.array(CLASS_NAMES)[cold_cls],
            models[clf_key].predict_proba(X_cold_test), free_flow, columns,
            models[reg_key].feature_importances_,
        )
        cold[key]["model_label"] = "XGBoost" if key == "xgboost" else "Random Forest"

        seen_pred = models[reg_key].predict(X_all[seen_time_idx])
        seen_cls = models[clf_key].predict(X_all[seen_time_idx])
        seen_time[key] = _evaluate_model(
            key,
            frame.loc[seen_time_idx, "average_speed"].to_numpy(dtype=float),
            seen_pred,
            np.array(CLASS_NAMES)[frame.loc[seen_time_idx, "congestion_level"].map(CLASS_TO_INT).to_numpy(dtype=int)],
            np.array(CLASS_NAMES)[seen_cls],
            models[clf_key].predict_proba(X_all[seen_time_idx]),
            frame.loc[seen_time_idx, "free_flow_speed"].to_numpy(dtype=float),
            columns,
            models[reg_key].feature_importances_,
        )
        seen_time[key]["model_label"] = "XGBoost" if key == "xgboost" else "Random Forest"

    # Per-road warm/cold metrics for the held-out corridors.
    per_road = {}
    xgb_warm_pred = models["xgb_reg"].predict(X_test)
    xgb_warm_cls = np.array(CLASS_NAMES)[models["xgb_clf"].predict(X_test)]
    xgb_cold_pred = models["xgb_reg"].predict(X_cold_test)
    xgb_cold_cls = np.array(CLASS_NAMES)[models["xgb_clf"].predict(X_cold_test)]
    warm_roads = _per_road_metrics(frame, test_idx, xgb_warm_pred, xgb_warm_cls)
    cold_roads = _per_road_metrics(frame, test_idx, xgb_cold_pred, xgb_cold_cls)
    for road_id in HELD_OUT_ROADS:
        per_road[road_id] = {
            "warm": warm_roads.get(road_id),
            "cold": cold_roads.get(road_id),
        }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(models["xgb_reg"], MODEL_DIR / f"spatial_xgb_reg_h{horizon}.joblib")
    joblib.dump(models["xgb_clf"], MODEL_DIR / f"spatial_xgb_clf_h{horizon}.joblib")
    joblib.dump(models["rf_reg"], MODEL_DIR / f"spatial_rf_reg_h{horizon}.joblib")
    joblib.dump(models["rf_clf"], MODEL_DIR / f"spatial_rf_clf_h{horizon}.joblib")
    SPATIAL_SCHEMA_PATH.write_text(json.dumps({"columns": columns, "fallback": fallback}, indent=2), encoding="utf-8")

    print(
        f"[generalize] unseen roads warm: XGB MAE={warm['xgboost']['regression']['mae']:.2f} | "
        f"cold: MAE={cold['xgboost']['regression']['mae']:.2f}"
    )
    return {
        "held_out_roads": HELD_OUT_ROADS,
        "warm": warm,
        "cold": cold,
        "seen_time": seen_time,
        "per_road": per_road,
        "cutoffs": cutoffs,
        "n_train": int(train_idx.sum()),
        "n_test": int(test_idx.sum()),
        "notes": [
            "Spatial models exclude road_id and corridor one-hot features.",
            "Warm history uses each held-out road's own past observations.",
            "Cold start removes all lag/rolling values and fills from road-type medians.",
            "The unseen-road test period is the same future window as the chronological test.",
        ],
    }


ROLLING_FOLDS = 4
ROLLING_MIN_TRAIN = 0.40
ROLLING_TREES = 140


def _tier_from_speed(speed: np.ndarray, free_flow_t: float, moderate_t: float, heavy_t: float) -> np.ndarray:
    return np.select(
        [speed > free_flow_t, speed >= moderate_t, speed >= heavy_t],
        ["Free Flow", "Moderate", "Heavy"],
        default="Severe",
    )


def _severe_note(per_class: dict, horizon: int) -> dict:
    severe = per_class.get("Severe", {})
    support = int(severe.get("support", 0))
    total = sum(int(item.get("support", 0)) for item in per_class.values()) or 1
    share = support / total
    if support == 0:
        note = (
            f"No Severe samples in the {horizon}h test window. Severe recall and F1 are undefined here, "
            "not zero."
        )
    elif share < 0.01:
        note = (
            f"Severe is rare: {support} test samples ({share * 100:.2f}% of the window). Treat its precision "
            "and recall as noisy."
        )
    else:
        note = f"Severe has {support} test samples ({share * 100:.2f}% of the window)."
    return {"support": support, "share": round(share, 5), "note": note}


def rolling_origin(frame: pd.DataFrame, horizon: int, folds: int = ROLLING_FOLDS) -> dict:
    """Expanding-window validation: train on all past data, test on the next block.

    Each fold fits its own fallback medians from the fold's training rows only.
    Later blocks are never seen by an earlier fit, so the result shows how the
    model holds up over several future windows, not one lucky test slice.
    """
    started = time.time()
    timestamps = np.sort(pd.to_datetime(frame["timestamp"]).unique())
    n_times = len(timestamps)
    if n_times < (folds + 1) * 24:
        return {"horizon": horizon, "folds": [], "note": "Not enough timestamps for rolling validation."}
    first_test = int(n_times * ROLLING_MIN_TRAIN)
    edges = np.linspace(first_test, n_times, folds + 1).astype(int)
    X_all, columns = make_design_matrix(frame)
    ts = pd.to_datetime(frame["timestamp"])
    valid = _valid_targets(frame)
    fold_rows: list[dict] = []

    for index in range(folds):
        start_ts = timestamps[edges[index]]
        end_ts = timestamps[min(edges[index + 1], n_times - 1)]
        train_mask = (ts < start_ts) & valid
        test_mask = (ts >= start_ts) & (ts <= end_ts) & valid
        if not train_mask.any() or not test_mask.any():
            continue
        fallback = compute_fallback(frame, columns, ts < start_ts)
        X_train = fill_features(X_all[train_mask], frame[train_mask], fallback)
        X_test = fill_features(X_all[test_mask], frame[test_mask], fallback)
        y_train = frame.loc[train_mask, "average_speed"].to_numpy(dtype=float)
        y_test = frame.loc[test_mask, "average_speed"].to_numpy(dtype=float)
        cls_train = frame.loc[train_mask, "congestion_level"].map(CLASS_TO_INT).to_numpy(dtype=int)
        cls_test = frame.loc[test_mask, "congestion_level"].map(CLASS_TO_INT).to_numpy(dtype=int)
        free_flow = frame.loc[test_mask, "free_flow_speed"].to_numpy(dtype=float)

        reg = XGBRegressor(
            n_estimators=ROLLING_TREES, max_depth=7, learning_rate=0.06, subsample=0.9,
            colsample_bytree=0.85, min_child_weight=3, reg_lambda=1.0, tree_method="hist",
            objective="reg:squarederror", n_jobs=2, random_state=RANDOM_STATE,
        )
        clf = XGBClassifier(
            n_estimators=ROLLING_TREES, max_depth=7, learning_rate=0.06, subsample=0.9,
            colsample_bytree=0.85, min_child_weight=3, reg_lambda=1.0, tree_method="hist",
            objective="multi:softprob", num_class=len(CLASS_NAMES), eval_metric="mlogloss",
            n_jobs=2, random_state=RANDOM_STATE,
        )
        reg.fit(X_train, y_train)
        clf.fit(X_train, cls_train)
        pred = np.clip(reg.predict(X_test), 5.0, np.maximum(free_flow, 5.0))
        cls_pred = np.array(CLASS_NAMES)[clf.predict(X_test)]
        true_names = np.array(CLASS_NAMES)[cls_test]
        classification = classification_metrics(true_names, cls_pred, clf.predict_proba(X_test))
        fold_rows.append(
            {
                "fold": index + 1,
                "train_end": str(start_ts),
                "test_start": str(start_ts),
                "test_end": str(end_ts),
                "n_train": int(train_mask.sum()),
                "n_test": int(test_mask.sum()),
                "regression": regression_metrics(y_test, pred),
                "classification": classification,
                "severe": _severe_note(classification["per_class"], horizon),
            }
        )

    def _stat(path: list[str]) -> dict:
        values = []
        for row in fold_rows:
            value = row
            for step in path:
                value = value.get(step)
            if isinstance(value, (int, float)):
                values.append(float(value))
        if not values:
            return {"mean": None, "std": None, "min": None, "max": None}
        return {
            "mean": round(float(np.mean(values)), 4),
            "std": round(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, 4),
            "min": round(float(min(values)), 4),
            "max": round(float(max(values)), 4),
        }

    summary = {
        "mae": _stat(["regression", "mae"]),
        "rmse": _stat(["regression", "rmse"]),
        "r2": _stat(["regression", "r2"]),
        "f1_macro": _stat(["classification", "f1_macro"]),
        "severe_recall": _stat(["classification", "per_class", "Severe", "recall"]),
    }
    print(
        f"[rolling] h={horizon}: {len(fold_rows)} folds, "
        f"MAE {summary['mae']['mean']:.2f} +/- {summary['mae']['std']:.2f} "
        f"({round(time.time() - started, 1)}s)"
    )
    return {
        "horizon": horizon,
        "folds": fold_rows,
        "summary": summary,
        "folds_requested": folds,
        "min_train_fraction": ROLLING_MIN_TRAIN,
        "window": "expanding training window, fixed future test blocks",
        "fit": "train-only fallback medians per fold; no test data touches fitting",
        "seconds": round(time.time() - started, 1),
    }


def class_imbalance_experiment(frame: pd.DataFrame, horizon: int = PRIMARY_HORIZON) -> dict:
    """Compare the default classifier with balanced sample weights.

    Both fits use the training window only. The validation window selects the
    winner, so the test window stays untouched.
    """
    train_mask, val_mask, _, cutoffs = split_time(frame, TRAIN_FRACTION, VAL_FRACTION)
    X_all, columns = make_design_matrix(frame)
    fallback = compute_fallback(frame, columns, train_mask)
    X = fill_features(X_all, frame, fallback)
    valid = _valid_targets(frame)
    train_idx = train_mask & valid
    val_idx = val_mask & valid
    X_train, X_val = X[train_idx], X[val_idx]
    cls_train = frame.loc[train_idx, "congestion_level"].map(CLASS_TO_INT).to_numpy(dtype=int)
    cls_val = frame.loc[val_idx, "congestion_level"].map(CLASS_TO_INT).to_numpy(dtype=int)
    true_names = np.array(CLASS_NAMES)[cls_val]
    counts = np.bincount(cls_train, minlength=len(CLASS_NAMES))
    weights = {cls: float(len(cls_train) / (len(CLASS_NAMES) * max(int(count), 1))) for cls, count in enumerate(counts)}
    sample_weight = np.array([weights[int(label)] for label in cls_train])

    def _fit(weighted: bool) -> np.ndarray:
        model = XGBClassifier(
            n_estimators=200, max_depth=7, learning_rate=0.06, subsample=0.9,
            colsample_bytree=0.85, min_child_weight=3, reg_lambda=1.0, tree_method="hist",
            objective="multi:softprob", num_class=len(CLASS_NAMES), eval_metric="mlogloss",
            n_jobs=2, random_state=RANDOM_STATE,
        )
        model.fit(X_train, cls_train, sample_weight=sample_weight if weighted else None)
        return model.predict(X_val)

    baseline = classification_metrics(true_names, np.array(CLASS_NAMES)[_fit(False)])
    balanced = classification_metrics(true_names, np.array(CLASS_NAMES)[_fit(True)])
    base_severe = baseline["per_class"]["Severe"]["recall"]
    bal_severe = balanced["per_class"]["Severe"]["recall"]
    base_macro = baseline["f1_macro"]
    bal_macro = balanced["f1_macro"]
    if bal_severe > base_severe:
        verdict = (
            f"Balanced weights raised Severe recall on validation from {base_severe:.3f} to {bal_severe:.3f}, "
            f"with macro F1 moving from {base_macro:.3f} to {bal_macro:.3f}."
        )
    elif bal_severe < base_severe:
        verdict = (
            f"Balanced weights lowered Severe recall on validation from {base_severe:.3f} to {bal_severe:.3f}, "
            f"and macro F1 moved from {base_macro:.3f} to {bal_macro:.3f}. The extra weight did not help this network."
        )
    else:
        verdict = (
            f"Balanced weights left Severe recall at {base_severe:.3f} on validation, with macro F1 moving from "
            f"{base_macro:.3f} to {bal_macro:.3f}."
        )
    serve_balanced = bal_macro > base_macro and bal_severe >= base_severe
    return {
        "horizon": horizon,
        "fit_split": "training window only",
        "selected_on": "validation window",
        "cutoffs": cutoffs,
        "train_class_counts": {name: int(counts[i]) for i, name in enumerate(CLASS_NAMES)},
        "class_weights": {name: round(weights[i], 4) for i, name in enumerate(CLASS_NAMES)},
        "baseline": baseline,
        "balanced_weights": balanced,
        "severe": {
            "baseline": _severe_note(baseline["per_class"], horizon),
            "balanced_weights": _severe_note(balanced["per_class"], horizon),
        },
        "serve_balanced_weights": bool(serve_balanced),
        "verdict": verdict,
        "note": (
            verdict
            + " Weights come from training rows only and the validation window picks the winner, so the test "
            "window stays clean. The served models keep the default classifier."
        ),
    }


def threshold_tuning_experiment(frame: pd.DataFrame, horizon: int = PRIMARY_HORIZON) -> dict:
    """Tune the Heavy and Severe speed-ratio cutoffs on validation, then test them."""
    train_mask, val_mask, test_mask, cutoffs = split_time(frame, TRAIN_FRACTION, VAL_FRACTION)
    X_all, columns = make_design_matrix(frame)
    fallback = compute_fallback(frame, columns, train_mask)
    X = fill_features(X_all, frame, fallback)
    valid = _valid_targets(frame)
    train_idx, val_idx, test_idx = train_mask & valid, val_mask & valid, test_mask & valid
    model = XGBRegressor(
        n_estimators=250, max_depth=7, learning_rate=0.06, subsample=0.9, colsample_bytree=0.85,
        min_child_weight=3, reg_lambda=1.0, tree_method="hist", objective="reg:squarederror",
        n_jobs=2, random_state=RANDOM_STATE,
    )
    model.fit(X[train_idx], frame.loc[train_idx, "average_speed"].to_numpy(dtype=float))

    def _speed(mask) -> np.ndarray:
        pred = np.clip(
            model.predict(X[mask]), 5.0, np.maximum(frame.loc[mask, "free_flow_speed"].to_numpy(dtype=float), 5.0)
        )
        return pred

    val_speed = _speed(val_idx)
    test_speed = _speed(test_idx)
    val_true = frame.loc[val_idx, "congestion_level"].to_numpy()
    test_true = frame.loc[test_idx, "congestion_level"].to_numpy()
    t = CONGESTION_THRESHOLDS
    grid_heavy = [18.0, 20.0, 22.0, 25.0]
    grid_severe = [12.0, 14.0, 16.0, 18.0]
    best = None
    for heavy in grid_heavy:
        for severe in grid_severe:
            if severe >= heavy:
                continue
            pred = _tier_from_speed(val_speed, t["free_flow"], t["moderate"], heavy)
            pred = np.where(val_speed < severe, "Severe", pred)
            macro = f1_score(val_true, pred, labels=CLASS_NAMES, average="macro", zero_division=0)
            if best is None or macro > best[0]:
                best = (float(macro), heavy, severe)
    _, best_heavy, best_severe = best
    tuned_val = _tier_from_speed(val_speed, t["free_flow"], t["moderate"], best_heavy)
    tuned_val = np.where(val_speed < best_severe, "Severe", tuned_val)
    tuned_test = _tier_from_speed(test_speed, t["free_flow"], t["moderate"], best_heavy)
    tuned_test = np.where(test_speed < best_severe, "Severe", tuned_test)
    default_test = congestion_from_speed(test_speed)
    tuned_metrics = classification_metrics(test_true, tuned_test)
    return {
        "horizon": horizon,
        "fit_split": "training window only",
        "selected_on": "validation macro F1",
        "cutoffs": cutoffs,
        "grid": {"heavy": grid_heavy, "severe": grid_severe, "free_flow": t["free_flow"], "moderate": t["moderate"]},
        "selected": {"heavy": best_heavy, "severe": best_severe, "validation_macro_f1": round(best[0], 4)},
        "default_thresholds": t,
        "validation": {
            "default_macro_f1": round(float(f1_score(val_true, congestion_from_speed(val_speed), labels=CLASS_NAMES, average="macro", zero_division=0)), 4),
            "tuned_macro_f1": round(float(f1_score(val_true, tuned_val, labels=CLASS_NAMES, average="macro", zero_division=0)), 4),
        },
        "test": {
            "default": classification_metrics(test_true, default_test),
            "tuned": tuned_metrics,
        },
        "severe": _severe_note(tuned_metrics["per_class"], horizon),
        "note": (
            "Only the ratio thresholds change. The served model keeps the documented 0.45 Severe cutoff, so "
            "the API and the UI agree. The tuned cutoffs are an experiment, not the served setting."
        ),
    }


def served_model_rationale(horizon_results: dict) -> dict:
    """Explain the served model with the measured per-horizon numbers."""
    rows = []
    for horizon in HORIZONS:
        result = horizon_results[str(horizon)]
        xgb = result["xgboost"]
        ar = result["ar_ridge"]
        rows.append(
            {
                "horizon": horizon,
                "xgboost_mae": xgb["regression"]["mae"],
                "ar_ridge_mae": ar["regression"]["mae"],
                "mae_gap": round(float(ar["regression"]["mae"]) - float(xgb["regression"]["mae"]), 4),
                "xgboost_f1_weighted": xgb["classification"]["f1_weighted"],
                "ar_ridge_has_classifier": False,
            }
        )
    wins = sum(1 for row in rows if row["mae_gap"] >= 0)
    first = rows[0]
    reasons = []
    if first["mae_gap"] < 0:
        reasons.append(
            f"At 1h AR-Lag Ridge is the best regression model ({first['ar_ridge_mae']:.2f} km/h MAE vs "
            f"XGBoost {first['xgboost_mae']:.2f}). One hour ahead is close to the last reading, so a lag model "
            "is hard to beat there."
        )
    reasons.append(
        f"XGBoost wins or ties in {wins} of {len(rows)} horizons by MAE, so one model family serves 1h, 3h and 6h "
        "consistently."
    )
    reasons.append(
        "Only XGBoost and Random Forest ship a congestion classifier. AR-Lag Ridge predicts speed only, so it "
        "cannot give tier probabilities for the map and the explanation panel."
    )
    reasons.append(
        "AR-Lag Ridge needs dense recent history. The API supports cold start and extrapolated times, where lag "
        "features are filled with road-type medians."
    )
    return {
        "served": "xgboost",
        "per_horizon": rows,
        "reasons": reasons,
        "note": "The served model is a product decision measured on the held-out test window, not a claim that XGBoost wins every horizon.",
    }


def _load_json(path: Path, default=None):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def train_all() -> dict:
    started = time.time()
    clean_path = DATA_DIR / "traffic_clean2.csv"
    if not clean_path.exists():
        raise SystemExit(f"Missing {clean_path}. Run python -m data.prepare first.")
    df = pd.read_csv(clean_path, parse_dates=["timestamp"])
    print(f"[train] Loaded {len(df):,} rows, {df['road_id'].nunique()} roads")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    horizon_results = {}
    schemas = {}
    for horizon in HORIZONS:
        results, schema = train_horizon(df, horizon)
        horizon_results[str(horizon)] = results
        schemas[str(horizon)] = schema

    seen_time = train_random_split(df, PRIMARY_HORIZON)
    spatial = train_spatial(df, PRIMARY_HORIZON)

    rolling = {}
    primary_frame = None
    for horizon in HORIZONS:
        frame = build_feature_frame(df, horizon)
        if horizon == PRIMARY_HORIZON:
            primary_frame = frame
        rolling[str(horizon)] = rolling_origin(frame, horizon)
    if primary_frame is None:  # pragma: no cover - config guard
        primary_frame = build_feature_frame(df, PRIMARY_HORIZON)
    class_imbalance = class_imbalance_experiment(primary_frame, PRIMARY_HORIZON)
    threshold_tuning = threshold_tuning_experiment(primary_frame, PRIMARY_HORIZON)

    primary = horizon_results[str(PRIMARY_HORIZON)]
    metrics = {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "dataset": _load_json(DATA_DIR / "dataset_info.json", {}),
        "calibration": _load_json(DATA_DIR / "calibration.json", {}),
        "missingness": _load_json(DATA_DIR / "missingness.json", {}),
        "cleaning": _load_json(DATA_DIR / "cleaning_report.json", {}),
        "generation": _load_json(DATA_DIR / "generation_meta.json", {}),
        "classes": CLASS_NAMES,
        "thresholds": CONGESTION_THRESHOLDS,
        "horizons": HORIZONS,
        "primary_horizon": PRIMARY_HORIZON,
        "models": horizon_results,
        "generalization": {
            "held_out_roads": HELD_OUT_ROADS,
            "seen_time": seen_time,
            "unseen_time": {
                "xgboost": primary["xgboost"],
                "random_forest": primary["random_forest"],
                "harmonic_ridge": primary["harmonic_ridge"],
                "ar_ridge": primary["ar_ridge"],
                "seasonal_naive": primary["seasonal_naive"],
            },
            "unseen_roads": spatial,
            "rolling": rolling,
            "class_imbalance": class_imbalance,
            "threshold_tuning": threshold_tuning,
        },
        "served_model_rationale": served_model_rationale(horizon_results),
        "data_mode": {
            "traffic": "simulated and calibrated on real I-94 demand shape",
            "rows": int(len(df)),
            "corridors": int(df["road_id"].nunique()),
            "weather": "simulated preset by default, optional live Open-Meteo reading",
            "sensors": "none - no live road sensors or GPS feeds",
        },
        "diagnostics": primary.get("_diagnostics", {}),
        "training": {
            "rows": int(len(df)),
            "roads": int(df["road_id"].nunique()),
            "features": int(primary["_meta"]["n_features"]),
            "horizons": HORIZONS,
            "primary_horizon": PRIMARY_HORIZON,
            "split": primary["_meta"]["cutoffs"],
            "n_train": primary["_meta"]["n_train"],
            "n_val": primary["_meta"]["n_val"],
            "n_test": primary["_meta"]["n_test"],
            "seconds": round(time.time() - started, 1),
            "served_model": "XGBoost (primary), Random Forest (comparison)",
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[train] Saved {METRICS_PATH}")

    # Analytics and figures are built after metrics so they can reuse them.
    from ml.analytics import build_analytics

    analytics = build_analytics(df, metrics)
    (ARTIFACT_DIR / "analytics.json").write_text(json.dumps(analytics, indent=2), encoding="utf-8")
    print(f"[train] Saved {ARTIFACT_DIR / 'analytics.json'}")

    from ml.plots import build_figures

    figures = build_figures(df, metrics, analytics)
    print(f"[train] Saved {len(figures)} figures to {FIGURE_DIR}")
    print(f"[train] Done in {time.time() - started:.1f}s")
    return metrics


def main() -> None:
    train_all()


if __name__ == "__main__":
    main()
