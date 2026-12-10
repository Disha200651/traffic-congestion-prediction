"""Generate saved PNG artifacts for the Model Lab and documentation."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.constants import CLASS_NAMES
from ml.config import FIGURE_DIR

BG = "#ffffff"
PANEL = "#f8fbff"
TEXT = "#122033"
MUTED = "#64748b"
CYAN = "#2563eb"
AMBER = "#d97706"
RED = "#dc2626"
GREEN = "#059669"
PURPLE = "#7c3aed"

plt.rcParams.update(
    {
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": "#dbe4f0",
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": "#e2e8f0",
        "grid.alpha": 0.9,
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "legend.facecolor": PANEL,
        "legend.edgecolor": "#dbe4f0",
        "savefig.facecolor": BG,
    }
)


def _save(fig, name: str) -> str:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return name


def _hourly_profile(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for label, subset, color in [
        ("Weekday", df[df["day_of_week"] < 5], CYAN),
        ("Weekend", df[df["day_of_week"] >= 5], AMBER),
    ]:
        profile = subset.groupby("hour")["speed_filled"].mean().reindex(range(24))
        ax.plot(profile.index, profile.values, marker="o", markersize=3, linewidth=2, label=label, color=color)
    ax.set_title("Average speed by hour")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Speed (km/h)")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, axis="y")
    ax.legend(frameon=False)
    return _save(fig, "hourly_profile.png")


def _weekly_profile(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    daily = df.groupby("day_of_week")["speed_filled"].mean().reindex(range(7))
    colors = [CYAN] * 5 + [AMBER] * 2
    ax.bar(range(7), daily.values, color=colors, width=0.65)
    ax.set_xticks(range(7))
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_title("Average speed by day of week")
    ax.set_ylabel("Speed (km/h)")
    ax.grid(True, axis="y")
    return _save(fig, "weekly_profile.png")


def _weather_impact(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    weather = df.groupby("weather_main")["speed_filled"].mean().sort_values()
    colors = [RED if w in {"Snow", "Rain", "Thunderstorm", "Fog", "Squall"} else CYAN for w in weather.index]
    ax.barh(weather.index, weather.values, color=colors, height=0.65)
    ax.set_title("Average speed by weather state")
    ax.set_xlabel("Speed (km/h)")
    ax.grid(True, axis="x")
    return _save(fig, "weather_impact.png")


def _model_comparison(metrics: dict) -> str:
    primary = metrics["models"][str(metrics["primary_horizon"])]
    names = ["xgboost", "random_forest", "harmonic_ridge", "ar_ridge", "seasonal_naive"]
    labels = ["XGBoost", "Random Forest", "Harmonic Ridge", "AR-Lag Ridge", "Seasonal Naive"]
    values = [primary[n]["regression"]["mae"] for n in names]
    colors = [CYAN, GREEN, PURPLE, AMBER, MUTED]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.bar(labels, values, color=colors, width=0.62)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.3, f"{value:.2f}", ha="center", color=TEXT, fontsize=8)
    ax.set_title("Test MAE at the 1-hour horizon")
    ax.set_ylabel("MAE (km/h)")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(True, axis="y")
    return _save(fig, "model_comparison.png")


def _feature_importance(metrics: dict) -> str:
    importance = metrics["diagnostics"]["feature_importance"]["xgboost"][:15]
    labels = [item["feature"] for item in importance][::-1]
    values = [item["importance"] for item in importance][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh(labels, values, color=CYAN, height=0.65)
    ax.set_title("Top XGBoost features")
    ax.set_xlabel("Relative importance")
    ax.grid(True, axis="x")
    return _save(fig, "feature_importance.png")


def _confusion(metrics: dict) -> str:
    cm = np.array(metrics["models"][str(metrics["primary_horizon"])]["xgboost"]["classification"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("XGBoost confusion matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = BG if cm[i, j] > cm.max() * 0.55 else TEXT
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, "confusion_matrix_xgb.png")


def _residuals(metrics: dict) -> str:
    rows = metrics["diagnostics"]["residuals"]
    actual = np.array([r["actual"] for r in rows])
    predicted = np.array([r["predicted"] for r in rows])
    residual = actual - predicted
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].scatter(actual, predicted, s=5, alpha=0.35, color=CYAN)
    low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
    axes[0].plot([low, high], [low, high], color=AMBER, linewidth=1.2, linestyle="--")
    axes[0].set_title("Actual vs predicted speed")
    axes[0].set_xlabel("Actual (km/h)")
    axes[0].set_ylabel("Predicted (km/h)")
    axes[0].grid(True)
    axes[1].hist(residual, bins=40, color=PURPLE, alpha=0.85)
    axes[1].axvline(0, color=AMBER, linewidth=1.2, linestyle="--")
    axes[1].set_title("Residual distribution")
    axes[1].set_xlabel("Actual - predicted (km/h)")
    axes[1].set_ylabel("Count")
    axes[1].grid(True, axis="y")
    fig.tight_layout()
    return _save(fig, "residuals.png")


def _generalization(metrics: dict) -> str:
    gen = metrics["generalization"]
    unseen = gen["unseen_roads"]
    values = [
        gen["seen_time"]["xgboost"]["regression"]["mae"],
        gen["unseen_time"]["xgboost"]["regression"]["mae"],
        unseen["warm"]["xgboost"]["regression"]["mae"],
        unseen["cold"]["xgboost"]["regression"]["mae"],
    ]
    labels = ["Seen time", "Unseen time", "Unseen roads\nwarm", "Unseen roads\ncold"]
    colors = [GREEN, CYAN, AMBER, RED]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    bars = ax.bar(labels, values, color=colors, width=0.6)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.3, f"{value:.2f}", ha="center", color=TEXT, fontsize=8)
    ax.set_title("XGBoost generalization (MAE)")
    ax.set_ylabel("MAE (km/h)")
    ax.grid(True, axis="y")
    return _save(fig, "generalization.png")


def _calibration(analytics: dict) -> str:
    cal = analytics["calibration"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(range(24), cal["real_weekday"], color=AMBER, linewidth=2, label="Real I-94 weekday")
    ax.plot(range(24), cal["synthetic_weekday"], color=CYAN, linewidth=2, linestyle="--", label="Simulated weekday")
    ax.plot(range(24), cal["real_weekend"], color=AMBER, linewidth=1.2, alpha=0.5, label="Real I-94 weekend")
    ax.plot(range(24), cal["synthetic_weekend"], color=CYAN, linewidth=1.2, alpha=0.5, linestyle="--", label="Simulated weekend")
    ax.set_title("Real-data calibration of the demand shape")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Normalised volume")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, axis="y")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    return _save(fig, "calibration.png")


def _missingness(metrics: dict) -> str:
    by_road = metrics["missingness"]["by_road"]
    roads = list(by_road.keys())
    values = [by_road[r]["speed_missing_pct"] * 100 for r in roads]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(roads, values, color=AMBER, width=0.65)
    ax.set_title("Missing speed observations by corridor")
    ax.set_ylabel("Missing (%)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, axis="y")
    return _save(fig, "missingness.png")


def build_figures(df: pd.DataFrame, metrics: dict, analytics: dict) -> list[str]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    figures = [
        _hourly_profile(df),
        _weekly_profile(df),
        _weather_impact(df),
        _model_comparison(metrics),
        _feature_importance(metrics),
        _confusion(metrics),
        _residuals(metrics),
        _generalization(metrics),
        _calibration(analytics),
        _missingness(metrics),
    ]
    return figures
