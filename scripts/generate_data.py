"""CLI entrypoint: generate the synthetic raw dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_generator import build_all  # noqa: E402
from src.config import CONFIG  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic warranty/telemetry dataset.")
    parser.add_argument("--vehicles", type=int, default=CONFIG.data.n_vehicles)
    parser.add_argument("--seed", type=int, default=CONFIG.data.seed)
    parser.add_argument("--no-write", action="store_true", help="Generate in memory only.")
    args = parser.parse_args()

    CONFIG.data.n_vehicles = args.vehicles
    CONFIG.data.seed = args.seed

    tables = build_all(write=not args.no_write)
    for name, df in tables.items():
        print(f"{name:12s} rows={len(df):>8,}  cols={df.shape[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
