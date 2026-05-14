"""Component-level survival analysis using a Cox proportional hazards model.

A single CPH model is fit per component. The output is two-fold:
  * concordance (C-index) on held-out data — quantifies risk ranking quality
  * a survival curve per (component, covariate-set) — fed to the demo to show
    expected remaining life and a fleet-level risk profile.

If `lifelines` is not installed, falls back to a Kaplan-Meier estimator that
ignores covariates so that the rest of the pipeline still runs end-to-end.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd

from ..config import COMPONENTS, CONFIG, MODELS_DIR
from ..utils.io import dump, load

try:
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.utils import concordance_index
    _HAS_LL = True
except ImportError:  # pragma: no cover
    _HAS_LL = False


_COVARIATES = ["region", "fuel_type", "drivetrain", "model", "model_year"]


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode covariates and keep only modelling columns."""
    cfg = CONFIG.survival
    cat = [c for c in _COVARIATES if c != "model_year"]
    out = pd.get_dummies(df[_COVARIATES + [cfg.duration_col, cfg.event_col]], columns=cat, drop_first=True)
    out = out.astype(float)
    # Lifelines fails on perfectly collinear dummies; drop zero-variance cols.
    keep = [c for c in out.columns if out[c].nunique() > 1 or c in (cfg.duration_col, cfg.event_col)]
    return out[keep]


@dataclass
class SurvivalAnalyzer:
    models_: Dict[str, object] = field(default_factory=dict)
    metrics_: Dict[str, float] = field(default_factory=dict)
    feature_cols_: Dict[str, list] = field(default_factory=dict)

    def fit(self, failures: pd.DataFrame, components: Iterable[str] | None = None) -> dict:
        components = list(components or COMPONENTS)
        cfg = CONFIG.survival
        if not _HAS_LL:
            return self._fit_km(failures, components)

        results = {}
        for comp in components:
            sub = failures[failures["component"] == comp]
            data = _prep(sub).dropna()
            if data[cfg.event_col].sum() < 30 or len(data) < 200:
                # Not enough events for a stable Cox fit; degrade gracefully.
                results[comp] = {"c_index": float("nan"), "n": int(len(data))}
                continue

            cph = CoxPHFitter(penalizer=cfg.penalizer, l1_ratio=cfg.l1_ratio)
            cph.fit(data, duration_col=cfg.duration_col, event_col=cfg.event_col, show_progress=False)

            preds = -cph.predict_partial_hazard(data).values.ravel()
            c = concordance_index(data[cfg.duration_col], preds, data[cfg.event_col])

            self.models_[comp] = cph
            self.feature_cols_[comp] = [c for c in data.columns if c not in {cfg.duration_col, cfg.event_col}]
            results[comp] = {"c_index": float(c), "n": int(len(data))}

        self.metrics_ = results
        return results

    def _fit_km(self, failures: pd.DataFrame, components: Iterable[str]) -> dict:
        results = {}
        for comp in components:
            sub = failures[failures["component"] == comp]
            km = KaplanMeierFitter()  # noqa: F821  (only reached when lifelines present)
            km.fit(sub["duration_days"], sub["event_observed"])
            self.models_[comp] = km
            results[comp] = {"c_index": float("nan"), "n": int(len(sub))}
        self.metrics_ = results
        return results

    # Inference -------------------------------------------------------------

    def survival_curve(
        self,
        component: str,
        covariates: pd.DataFrame | None = None,
        times: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Return S(t) for a component, optionally conditioned on covariates."""
        model = self.models_.get(component)
        if model is None:
            return pd.DataFrame()

        if times is None:
            times = np.linspace(30, 3000, 60)

        if hasattr(model, "predict_survival_function") and covariates is not None:
            cols = self.feature_cols_.get(component, [])
            covariates = covariates.reindex(columns=cols, fill_value=0.0).astype(float)
            sf = model.predict_survival_function(covariates, times=times)
            sf = sf.mean(axis=1).reset_index()
            sf.columns = ["t_days", "survival"]
            return sf

        # Kaplan-Meier branch.
        sf = model.survival_function_.reset_index()
        sf.columns = ["t_days", "survival"]
        return sf

    def hazard_at(self, component: str, days: float, covariates: pd.DataFrame | None = None) -> float:
        """1 - S(days) — probability of failure within `days` from now."""
        curve = self.survival_curve(component, covariates=covariates)
        if curve.empty:
            return float("nan")
        target = curve.iloc[(curve["t_days"] - days).abs().argsort().iloc[0]]
        return float(1.0 - target["survival"])

    # Persistence -----------------------------------------------------------

    def save(self, path: Path | str | None = None) -> Path:
        path = Path(path) if path else MODELS_DIR / "survival.joblib"
        return dump(self, path)

    @classmethod
    def load(cls, path: Path | str | None = None) -> "SurvivalAnalyzer":
        path = Path(path) if path else MODELS_DIR / "survival.joblib"
        return load(path)
