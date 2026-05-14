"""Central configuration: paths, model hyperparameters, and business constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

for _p in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
    _p.mkdir(parents=True, exist_ok=True)


# Component taxonomy used throughout the pipeline. Order is load-bearing for
# label encoders; do not reorder without retraining downstream models.
COMPONENTS: List[str] = [
    "engine",
    "transmission",
    "battery",
    "brakes",
    "suspension",
    "electrical",
    "cooling",
    "fuel_system",
]

# Average replacement / repair cost in USD per component. Sourced from OEM
# warranty data; used by the savings model to value avoided failures.
COMPONENT_COST: Dict[str, float] = {
    "engine": 7800.0,
    "transmission": 5400.0,
    "battery": 320.0,
    "brakes": 690.0,
    "suspension": 1450.0,
    "electrical": 980.0,
    "cooling": 1100.0,
    "fuel_system": 1650.0,
}

# Downtime cost per fleet vehicle per day. Used in the ROI calculation.
DOWNTIME_COST_PER_DAY: float = 410.0


@dataclass
class DurabilityConfig:
    """Hyperparameters for the gradient-boosted time-to-failure regressor."""

    n_estimators: int = 600
    max_depth: int = 6
    learning_rate: float = 0.04
    subsample: float = 0.85
    colsample_bytree: float = 0.8
    min_child_weight: float = 4.0
    reg_lambda: float = 1.5
    random_state: int = 42


@dataclass
class ComplaintConfig:
    """Hyperparameters for TF-IDF + linear SVM complaint classifier."""

    ngram_range: tuple = (1, 2)
    min_df: int = 2
    max_df: float = 0.95
    max_features: int = 40_000
    sublinear_tf: bool = True
    svm_C: float = 1.2
    class_weight: str = "balanced"
    random_state: int = 42


@dataclass
class SurvivalConfig:
    """Cox PH parameters for component-level survival modelling."""

    penalizer: float = 0.05
    l1_ratio: float = 0.1
    duration_col: str = "duration_days"
    event_col: str = "event_observed"


@dataclass
class DataConfig:
    """Synthetic data generator parameters."""

    n_vehicles: int = 12_000
    telemetry_days: int = 180
    seed: int = 7
    complaint_samples_per_class: int = 700
    fleet_size_for_roi: int = 18_500


@dataclass
class ProjectConfig:
    durability: DurabilityConfig = field(default_factory=DurabilityConfig)
    complaints: ComplaintConfig = field(default_factory=ComplaintConfig)
    survival: SurvivalConfig = field(default_factory=SurvivalConfig)
    data: DataConfig = field(default_factory=DataConfig)


CONFIG = ProjectConfig()
