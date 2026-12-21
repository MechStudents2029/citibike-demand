"""Hourly Citi Bike station demand, dock-imbalance risk and prediction uncertainty.

Day 1: data pipeline and leak-free baselines. Day 2: leak-free horizon
features, Ridge and gradient-boosting models, validation-tuned risk thresholds.
Day 3: probabilistic risk classifiers, Platt/isotonic calibration, hourly Top-K
dispatch metrics, and split-conformal prediction intervals.
"""

from citibike.baselines import (
    SameHourLastWeekBaseline,
    SameHourYesterdayBaseline,
    StationHourOfWeekMeanBaseline,
)
from citibike.data import chronological_split, load_panel
from citibike.features import FeaturePipeline, StationStatsEncoder, build_features, feature_names, fit_station_stats
from citibike.models import HGBDemandModel, RidgeDemandModel, tune_risk_thresholds
from citibike.risk import (
    HGBRiskClassifier,
    IsotonicCalibrator,
    PlattCalibrator,
    SplitConformalInterval,
    average_precision,
    brier_score,
    evaluate_intervals,
    expected_calibration_error,
    hourly_topk_metrics,
    roc_auc,
    tune_probability_threshold,
)

__version__ = "0.3.0"

__all__ = [
    "FeaturePipeline",
    "HGBDemandModel",
    "HGBRiskClassifier",
    "IsotonicCalibrator",
    "PlattCalibrator",
    "RidgeDemandModel",
    "SameHourLastWeekBaseline",
    "SameHourYesterdayBaseline",
    "SplitConformalInterval",
    "StationHourOfWeekMeanBaseline",
    "StationStatsEncoder",
    "average_precision",
    "brier_score",
    "build_features",
    "chronological_split",
    "evaluate_intervals",
    "expected_calibration_error",
    "feature_names",
    "fit_station_stats",
    "hourly_topk_metrics",
    "load_panel",
    "roc_auc",
    "tune_probability_threshold",
    "tune_risk_thresholds",
    "__version__",
]
