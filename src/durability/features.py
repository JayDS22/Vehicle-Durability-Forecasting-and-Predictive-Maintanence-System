"""Feature engineering for the time-to-failure regressor.

The model is trained on a panel of (vehicle, component) observations. For each
row we summarise the vehicle's telemetry over the most recent window into a
fixed-length vector of statistics, then concatenate static vehicle attributes
and a one-hot component indicator.

Target: `duration_days` remaining until the (next) failure of the given
component, restricted to observed (uncensored) events.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from ..config import COMPONENTS


_TELEMETRY_NUMERIC = [
    "mileage_km",
    "coolant_temp_c",
    "vibration_g",
    "engine_load",
    "oil_pressure_kpa",
    "battery_voltage",
    "rpm_avg",
    "throttle_pos",
    "brake_events",
]


def _telemetry_aggregates(telemetry: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """Reduce telemetry panel to one feature row per VIN.

    Uses the last `window` days, capturing both level (mean) and dispersion
    (std, p95) — failures are usually preceded by both a shift and a widening
    in sensor distributions.
    """
    if telemetry.empty:
        return pd.DataFrame(columns=["vin"])

    recent = telemetry.sort_values(["vin", "day_index"]).groupby("vin").tail(window)
    grouped = recent.groupby("vin")[_TELEMETRY_NUMERIC]

    mean = grouped.mean().add_suffix("_mean")
    std = grouped.std(ddof=0).add_suffix("_std").fillna(0.0)
    p95 = grouped.quantile(0.95).add_suffix("_p95")
    last = recent.groupby("vin")[_TELEMETRY_NUMERIC].last().add_suffix("_last")

    return pd.concat([mean, std, p95, last], axis=1).reset_index()


def build_durability_features(
    failures: pd.DataFrame,
    vehicles: pd.DataFrame,
    telemetry: pd.DataFrame,
    observed_only: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Join the three raw tables into model-ready (X, y).

    Returns features and the target series (days-to-failure). Categorical
    columns are one-hot encoded; missing telemetry summaries are imputed by
    the column median so that vehicles without recent telemetry can still be
    scored at inference time.
    """
    df = failures.merge(vehicles, on="vin", how="left", suffixes=("", "_v"))
    if observed_only:
        df = df[df["event_observed"] == 1].copy()

    tele = _telemetry_aggregates(telemetry)
    df = df.merge(tele, on="vin", how="left")

    for c in tele.columns:
        if c == "vin":
            continue
        df[c] = df[c].fillna(df[c].median())

    df = pd.get_dummies(
        df,
        columns=["component", "region", "fuel_type", "drivetrain", "model"],
        drop_first=False,
    )

    # Guarantee every component dummy column exists even if a batch is missing
    # one — keeps the feature matrix shape stable across train and inference.
    for comp in COMPONENTS:
        col = f"component_{comp}"
        if col not in df.columns:
            df[col] = 0

    drop_cols = ["vin", "duration_days", "event_observed"]
    y = df["duration_days"].astype(float)
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])

    X = X.select_dtypes(include=[np.number, bool]).astype(float)
    return X, y


def feature_columns(X: pd.DataFrame) -> list[str]:
    return list(X.columns)


def align_columns(X: pd.DataFrame, expected: Iterable[str]) -> pd.DataFrame:
    """Reindex a feature frame to the training columns, padding with zeros."""
    expected = list(expected)
    return X.reindex(columns=expected, fill_value=0.0)
