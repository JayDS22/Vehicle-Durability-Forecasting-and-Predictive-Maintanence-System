"""Train every model end-to-end and persist artifacts to ./models.

Usage:
    python scripts/train_all.py            # uses cached raw data if present
    python scripts/train_all.py --rebuild  # regenerate data, then train
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.complaints import ComplaintClassifier  # noqa: E402
from src.config import MODELS_DIR, RAW_DIR  # noqa: E402
from src.data_generator import build_all  # noqa: E402
from src.durability import DurabilityForecaster, build_durability_features  # noqa: E402
from src.survival import SurvivalAnalyzer  # noqa: E402


def _load_raw(rebuild: bool) -> dict[str, pd.DataFrame]:
    needed = ["vehicles.csv", "telemetry.csv", "failures.csv", "complaints.csv"]
    have_all = all((RAW_DIR / n).exists() for n in needed)
    if rebuild or not have_all:
        print("[data] generating synthetic dataset...")
        return build_all(write=True)
    print("[data] loading cached raw dataset...")
    return {
        "vehicles":   pd.read_csv(RAW_DIR / "vehicles.csv"),
        "telemetry":  pd.read_csv(RAW_DIR / "telemetry.csv"),
        "failures":   pd.read_csv(RAW_DIR / "failures.csv"),
        "complaints": pd.read_csv(RAW_DIR / "complaints.csv"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="Regenerate raw data before training.")
    args = parser.parse_args()

    raw = _load_raw(args.rebuild)

    metrics: dict[str, dict] = {}

    # 1) Durability forecaster ------------------------------------------------
    t0 = time.time()
    print("[durability] building features...")
    X, y = build_durability_features(raw["failures"], raw["vehicles"], raw["telemetry"])
    print(f"[durability] X={X.shape} y={y.shape}; training...")
    dur = DurabilityForecaster()
    metrics["durability"] = dur.fit(X, y)
    metrics["durability"]["elapsed_s"] = round(time.time() - t0, 2)
    dur.save()
    print(f"[durability] MAPE={metrics['durability']['mape']:.2f}%  "
          f"R^2={metrics['durability']['r2']:.3f}  "
          f"in {metrics['durability']['elapsed_s']}s")

    # 2) Complaint classifier -------------------------------------------------
    t0 = time.time()
    print("[complaints] training TF-IDF + linear SVM...")
    clf = ComplaintClassifier()
    res = clf.fit(raw["complaints"])
    metrics["complaints"] = {
        "f1_macro":    res["f1_macro"],
        "f1_weighted": res["f1_weighted"],
        "n_train":     res["n_train"],
        "n_test":      res["n_test"],
        "elapsed_s":   round(time.time() - t0, 2),
    }
    clf.save()
    print(f"[complaints] F1_macro={metrics['complaints']['f1_macro']:.3f}  "
          f"F1_weighted={metrics['complaints']['f1_weighted']:.3f}  "
          f"in {metrics['complaints']['elapsed_s']}s")

    # 3) Survival analyzer ----------------------------------------------------
    t0 = time.time()
    print("[survival] fitting per-component Cox PH models...")
    surv = SurvivalAnalyzer()
    surv.fit(raw["failures"])
    surv.save()
    c_indices = [m["c_index"] for m in surv.metrics_.values() if m["c_index"] == m["c_index"]]
    mean_c = sum(c_indices) / len(c_indices) if c_indices else float("nan")
    metrics["survival"] = {
        "mean_c_index":  float(mean_c),
        "per_component": surv.metrics_,
        "elapsed_s":     round(time.time() - t0, 2),
    }
    print(f"[survival] mean C-index={mean_c:.3f}  in {metrics['survival']['elapsed_s']}s")

    metrics_path = MODELS_DIR / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str))
    print(f"[done] metrics written to {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
