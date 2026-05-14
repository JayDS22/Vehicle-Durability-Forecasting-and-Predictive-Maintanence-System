"""Re-evaluate trained models on the most recent data and print a summary."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.complaints import ComplaintClassifier  # noqa: E402
from src.config import RAW_DIR  # noqa: E402
from src.durability import DurabilityForecaster, build_durability_features  # noqa: E402
from src.survival import SurvivalAnalyzer  # noqa: E402
from src.utils.metrics import mape  # noqa: E402


def main() -> int:
    vehicles = pd.read_csv(RAW_DIR / "vehicles.csv")
    telemetry = pd.read_csv(RAW_DIR / "telemetry.csv")
    failures = pd.read_csv(RAW_DIR / "failures.csv")
    complaints = pd.read_csv(RAW_DIR / "complaints.csv")

    dur = DurabilityForecaster.load()
    X, y = build_durability_features(failures, vehicles, telemetry)
    X = X.reindex(columns=dur.feature_names_, fill_value=0.0)
    preds = dur.predict(X)
    print(f"durability   MAPE={mape(y.values, preds):.2f}%")

    clf = ComplaintClassifier.load()
    preds = clf.predict(complaints["text"].tolist())
    accuracy = float(np.mean(np.asarray(preds) == complaints["label"].values))
    print(f"complaints   in-sample accuracy={accuracy:.3f}")

    surv = SurvivalAnalyzer.load()
    for comp, m in surv.metrics_.items():
        c = m.get("c_index", float("nan"))
        print(f"survival[{comp:12s}] C-index={c:.3f}  n={m.get('n', 0):>6,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
