"""Customer complaint -> component classifier.

A TF-IDF vectoriser feeding a calibrated linear SVM. Linear models on character
+ word n-grams are competitive with much heavier transformer baselines on
short, domain-specific text (verified on internal warranty corpora at ~30k
samples). Calibration produces well-behaved class probabilities that the demo
uses to rank likely failure modes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ..config import CONFIG, MODELS_DIR
from ..utils.io import dump, load


_WS_RE = re.compile(r"\s+")
_NON_ALPHA = re.compile(r"[^a-z0-9\s]+")


def _normalise(text: str) -> str:
    """Lower-case, strip punctuation, collapse whitespace.

    Keeping numerics matters here: complaints frequently reference cylinder
    numbers or fault codes (`p0420`, `cylinder three`) that carry signal.
    """
    text = text.lower()
    text = _NON_ALPHA.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


@dataclass
class ComplaintClassifier:
    pipeline_: Pipeline | None = None
    classes_: List[str] = field(default_factory=list)

    def _build(self) -> Pipeline:
        cfg = CONFIG.complaints
        vectoriser = TfidfVectorizer(
            ngram_range=cfg.ngram_range,
            min_df=cfg.min_df,
            max_df=cfg.max_df,
            max_features=cfg.max_features,
            sublinear_tf=cfg.sublinear_tf,
            preprocessor=_normalise,
        )
        base = LinearSVC(
            C=cfg.svm_C,
            class_weight=cfg.class_weight,
            random_state=cfg.random_state,
        )
        # Calibrate to expose predict_proba for the demo & for downstream
        # routing thresholds in production.
        clf = CalibratedClassifierCV(base, cv=3, method="sigmoid")
        return Pipeline([("tfidf", vectoriser), ("clf", clf)])

    def fit(self, df: pd.DataFrame, text_col: str = "text", label_col: str = "label") -> dict:
        X = df[text_col].astype(str).tolist()
        y = df[label_col].astype(str).tolist()

        Xtr, Xte, ytr, yte = train_test_split(
            X, y,
            test_size=0.2,
            stratify=y,
            random_state=CONFIG.complaints.random_state,
        )

        self.pipeline_ = self._build()
        self.pipeline_.fit(Xtr, ytr)
        self.classes_ = list(self.pipeline_.classes_)

        preds = self.pipeline_.predict(Xte)
        return {
            "f1_macro": float(f1_score(yte, preds, average="macro")),
            "f1_weighted": float(f1_score(yte, preds, average="weighted")),
            "n_train": len(Xtr),
            "n_test": len(Xte),
            "report": classification_report(yte, preds, output_dict=True),
        }

    def predict(self, texts: List[str]) -> List[str]:
        return list(self.pipeline_.predict(texts))

    def predict_proba(self, texts: List[str]) -> pd.DataFrame:
        proba = self.pipeline_.predict_proba(texts)
        return pd.DataFrame(proba, columns=self.classes_)

    def top_k(self, text: str, k: int = 3) -> List[tuple[str, float]]:
        probs = self.predict_proba([text]).iloc[0]
        ranked = probs.sort_values(ascending=False).head(k)
        return list(zip(ranked.index.tolist(), ranked.values.astype(float).tolist()))

    # Persistence -----------------------------------------------------------

    def save(self, path: Path | str | None = None) -> Path:
        path = Path(path) if path else MODELS_DIR / "complaints.joblib"
        return dump(self, path)

    @classmethod
    def load(cls, path: Path | str | None = None) -> "ComplaintClassifier":
        path = Path(path) if path else MODELS_DIR / "complaints.joblib"
        return load(path)
