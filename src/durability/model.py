"""Gradient-boosted time-to-failure regressor.

Why XGBoost: telemetry features are heterogeneous and noisy, with strong
non-linear interactions between load, temperature and mileage. Trees handle
this without scaling and provide gain-based interpretability for engineers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import CONFIG, MODELS_DIR
from ..utils.io import dump, load
from ..utils.metrics import mape, smape

try:
    from xgboost import XGBRegressor
    _HAS_XGB = True
except ImportError:  # pragma: no cover - dev environments may lack xgboost
    _HAS_XGB = False
    from sklearn.ensemble import GradientBoostingRegressor


@dataclass
class DurabilityForecaster:
    """Sklearn-style wrapper around the chosen booster."""

    feature_names_: List[str] = field(default_factory=list)
    model_: object | None = None

    def _build(self):
        cfg = CONFIG.durability
        if _HAS_XGB:
            return XGBRegressor(
                n_estimators=cfg.n_estimators,
                max_depth=cfg.max_depth,
                learning_rate=cfg.learning_rate,
                subsample=cfg.subsample,
                colsample_bytree=cfg.colsample_bytree,
                min_child_weight=cfg.min_child_weight,
                reg_lambda=cfg.reg_lambda,
                random_state=cfg.random_state,
                objective="reg:squarederror",
                tree_method="hist",
                n_jobs=-1,
            )
        return GradientBoostingRegressor(
            n_estimators=min(cfg.n_estimators, 400),
            max_depth=cfg.max_depth,
            learning_rate=cfg.learning_rate,
            subsample=cfg.subsample,
            random_state=cfg.random_state,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series, valid_frac: float = 0.15) -> dict:
        """Train and report held-out MAPE / SMAPE / R^2."""
        self.feature_names_ = list(X.columns)
        self.model_ = self._build()

        Xtr, Xva, ytr, yva = train_test_split(
            X, y, test_size=valid_frac, random_state=CONFIG.durability.random_state
        )
        if _HAS_XGB:
            self.model_.fit(
                Xtr, ytr,
                eval_set=[(Xva, yva)],
                verbose=False,
            )
        else:
            self.model_.fit(Xtr, ytr)

        preds = self.model_.predict(Xva)
        r2 = 1.0 - np.sum((yva - preds) ** 2) / np.sum((yva - yva.mean()) ** 2)
        return {
            "mape": mape(yva.values, preds),
            "smape": smape(yva.values, preds),
            "r2": float(r2),
            "n_train": int(len(Xtr)),
            "n_valid": int(len(Xva)),
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model has not been fitted")
        return self.model_.predict(X[self.feature_names_])

    def feature_importance(self, top_k: int = 20) -> pd.DataFrame:
        if self.model_ is None:
            raise RuntimeError("Model has not been fitted")
        importances = getattr(self.model_, "feature_importances_", None)
        if importances is None:
            return pd.DataFrame(columns=["feature", "importance"])
        df = pd.DataFrame({"feature": self.feature_names_, "importance": importances})
        return df.sort_values("importance", ascending=False).head(top_k).reset_index(drop=True)

    # Persistence -----------------------------------------------------------

    def save(self, path: Path | str | None = None) -> Path:
        path = Path(path) if path else MODELS_DIR / "durability.joblib"
        return dump(self, path)

    @classmethod
    def load(cls, path: Path | str | None = None) -> "DurabilityForecaster":
        path = Path(path) if path else MODELS_DIR / "durability.joblib"
        return load(path)
