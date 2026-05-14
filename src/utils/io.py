"""Tiny I/O helpers — keeping serialization out of model code."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib


def dump(obj: Any, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    return path


def load(path: Path | str) -> Any:
    return joblib.load(Path(path))
