"""Hourly Citi Bike station demand and dock-imbalance risk.

Day 1: data pipeline and leak-free baselines. Day 2: leak-free horizon
features, Ridge and gradient-boosting models, validation-tuned risk thresholds.
"""

from citibike.baselines import (
    SameHourLastWeekBaseline,
    SameHourYesterdayBaseline,
    StationHourOfWeekMeanBaseline,
)
from citibike.data import chronological_split, load_panel
from citibike.features import FeaturePipeline, StationStatsEncoder, build_features, feature_names, fit_station_stats
from citibike.models import HGBDemandModel, RidgeDemandModel, tune_risk_thresholds

__version__ = "0.2.0"

__all__ = [
    "FeaturePipeline",
    "HGBDemandModel",
    "RidgeDemandModel",
    "SameHourLastWeekBaseline",
    "SameHourYesterdayBaseline",
    "StationHourOfWeekMeanBaseline",
    "StationStatsEncoder",
    "build_features",
    "chronological_split",
    "feature_names",
    "fit_station_stats",
    "load_panel",
    "tune_risk_thresholds",
    "__version__",
]
