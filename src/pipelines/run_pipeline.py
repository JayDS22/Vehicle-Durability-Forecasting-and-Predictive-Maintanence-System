"""Executes the SQL ETL against DuckDB and returns the resulting tables.

DuckDB is used as an embedded, file-less analytics engine. The same SQL also
runs against Postgres with `QUANTILE_CONT` replaced by `PERCENTILE_CONT`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from ..config import PROCESSED_DIR, ROOT


SQL_PATH = Path(__file__).with_name("etl.sql")


def run_pipeline() -> Dict[str, pd.DataFrame]:
    """Execute etl.sql and return the three result tables in-memory."""
    import duckdb

    con = duckdb.connect()
    con.execute(f"PRAGMA threads={4}")
    # Anchor relative paths so the SQL runs regardless of CWD.
    con.execute(f"SET file_search_path='{ROOT}'")

    sql = SQL_PATH.read_text()
    # DuckDB's `COPY ... TO` requires the target directory to exist.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    con.execute(sql)

    return {
        "vehicle_telemetry_summary": con.execute("SELECT * FROM vehicle_telemetry_summary").df(),
        "component_risk_scores":     con.execute("SELECT * FROM component_risk_scores").df(),
        "fleet_kpis":                con.execute("SELECT * FROM fleet_kpis").df(),
    }


if __name__ == "__main__":
    results = run_pipeline()
    for name, df in results.items():
        print(f"{name:32s} rows={len(df):>6,} cols={df.shape[1]}")
