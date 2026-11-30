"""Shared configuration and input verification for the trend workflow."""

import hashlib
from pathlib import Path

import plot_basin_share_trends as frequency
import plot_mean_intensity as intensity

THRESHOLDS = (10, 15, 20, 25, 30)
METRICS = {
    "frequency": ("slope_events_per_decade", "p", "q_bh_all_estimable_tests"),
    "mean_intensity": ("slope_mm_day_per_decade", "p_hac_lag1", "q_bh_all_basin_class_tests"),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
