"""Power BI handoff layer.

Power BI ingests CSV / Parquet over a shared mount or a published OneLake
dataset. This module produces a single set of files in `reports/powerbi/`
with the column names and types the published `.pbix` template expects.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import COMPONENT_COST, DOWNTIME_COST_PER_DAY, REPORTS_DIR


POWERBI_DIR = REPORTS_DIR / "powerbi"


def _ensure_dir() -> Path:
    POWERBI_DIR.mkdir(parents=True, exist_ok=True)
    return POWERBI_DIR


def export_fleet_dashboard(
    fleet_kpis: pd.DataFrame,
    risk_scores: pd.DataFrame,
    forecast_horizon_days: int = 90,
) -> dict[str, Path]:
    """Write the three CSVs the Power BI template binds to.

    Returns the absolute paths of the written files so a calling orchestrator
    can log them as artifacts (e.g. MLflow, ADF).
    """
    out_dir = _ensure_dir()

    kpis = fleet_kpis.copy()
    kpis["downtime_cost_per_day_usd"] = DOWNTIME_COST_PER_DAY
    kpis["unit_cost_usd"] = kpis["component"].map(COMPONENT_COST).fillna(kpis.get("unit_cost_usd"))
    kpis["forecast_horizon_days"] = forecast_horizon_days

    files = {
        "fleet_kpis":        out_dir / "fleet_kpis.csv",
        "risk_by_component": out_dir / "risk_by_component.csv",
        "savings_summary":   out_dir / "savings_summary.csv",
    }

    kpis.to_csv(files["fleet_kpis"], index=False)
    risk_scores.to_csv(files["risk_by_component"], index=False)

    savings = (
        kpis.groupby("component", as_index=False)
        .agg(
            reactive_cost_usd=("reactive_cost_usd", "sum"),
            proactive_cost_usd_estimate=("proactive_cost_usd_estimate", "sum"),
            forecast_savings_usd=("forecast_savings_usd", "sum"),
        )
        .sort_values("forecast_savings_usd", ascending=False)
    )
    savings.to_csv(files["savings_summary"], index=False)
    return files
