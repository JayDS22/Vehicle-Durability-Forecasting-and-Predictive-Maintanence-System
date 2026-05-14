"""CLI entrypoint: run the SQL ETL pipeline against the raw CSVs."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipelines.run_pipeline import run_pipeline  # noqa: E402
from src.reporting.powerbi_export import export_fleet_dashboard  # noqa: E402


def main() -> int:
    tables = run_pipeline()
    for name, df in tables.items():
        print(f"{name:32s} rows={len(df):>6,} cols={df.shape[1]}")

    paths = export_fleet_dashboard(tables["fleet_kpis"], tables["component_risk_scores"])
    for k, p in paths.items():
        print(f"powerbi:{k:20s} -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
