"""End-to-end smoke tests. Run a tiny version of every component to catch
schema drift and import-time errors quickly. Heavier accuracy checks live in
training scripts and CI dashboards."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.complaints import ComplaintClassifier  # noqa: E402
from src.config import CONFIG  # noqa: E402
from src.data_generator import build_all  # noqa: E402
from src.durability import DurabilityForecaster, build_durability_features  # noqa: E402
from src.survival import SurvivalAnalyzer  # noqa: E402


@pytest.fixture(scope="module")
def small_dataset():
    CONFIG.data.n_vehicles = 600
    CONFIG.data.complaint_samples_per_class = 80
    CONFIG.data.telemetry_days = 60
    return build_all(write=False)


def test_data_shapes(small_dataset):
    assert len(small_dataset["vehicles"]) == 600
    assert {"vin", "model", "region"}.issubset(small_dataset["vehicles"].columns)
    assert (small_dataset["failures"]["duration_days"] >= 0).all()
    assert small_dataset["complaints"]["label"].nunique() >= 6


def test_durability_trains(small_dataset):
    X, y = build_durability_features(
        small_dataset["failures"], small_dataset["vehicles"], small_dataset["telemetry"]
    )
    assert len(X) == len(y)
    assert X.shape[1] > 10

    model = DurabilityForecaster()
    metrics = model.fit(X, y)
    assert np.isfinite(metrics["mape"])
    assert np.isfinite(metrics["r2"])
    preds = model.predict(X.head(5))
    assert len(preds) == 5


def test_complaint_classifier(small_dataset):
    clf = ComplaintClassifier()
    metrics = clf.fit(small_dataset["complaints"])
    assert metrics["f1_macro"] > 0.4
    probs = clf.predict_proba(["engine stalls at idle"])
    assert isinstance(probs, pd.DataFrame)
    assert abs(probs.sum(axis=1).iloc[0] - 1.0) < 1e-6


def test_survival_analyzer(small_dataset):
    surv = SurvivalAnalyzer()
    res = surv.fit(small_dataset["failures"])
    assert set(res.keys()).issubset(set(__import__("src.config", fromlist=["COMPONENTS"]).COMPONENTS))
    fitted = [c for c, m in res.items() if np.isfinite(m["c_index"])]
    # Expect at least a few components to have enough events.
    assert len(fitted) >= 3
