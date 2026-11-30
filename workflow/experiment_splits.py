"""Single source of truth for the reciprocal hydrologic-year experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

import pandas as pd


@dataclass(frozen=True)
class DateRange:
    start: str
    end: str

    def timestamps(self) -> Tuple[pd.Timestamp, pd.Timestamp]:
        return pd.Timestamp(self.start), pd.Timestamp(self.end)


@dataclass(frozen=True)
class TemporalSplit:
    """A 15-year train/test split with a temporary 14/1 epoch calibration."""

    scenario_id: str
    train: DateRange
    epoch_train: DateRange
    epoch_selection: DateRange
    test: DateRange

    def __post_init__(self) -> None:
        ranges = (self.train, self.epoch_train, self.epoch_selection, self.test)
        for period in ranges:
            start, end = period.timestamps()
            if start > end:
                raise ValueError("A period starts after it ends")
        one_day = pd.Timedelta(days=1)
        epoch_train_start, epoch_train_end = self.epoch_train.timestamps()
        selection_start, selection_end = self.epoch_selection.timestamps()
        train_start, train_end = self.train.timestamps()
        test_start, test_end = self.test.timestamps()
        if epoch_train_start != train_start:
            raise ValueError("epoch_train must start with the full training period")
        if epoch_train_end + one_day != selection_start or selection_end != train_end:
            raise ValueError("The 14/1 epoch-calibration periods must exactly cover train")
        if max(train_start, test_start) <= min(train_end, test_end):
            raise ValueError("Train and test periods must not overlap")

    def period(self, name: str) -> DateRange:
        if name not in {"train", "epoch_train", "epoch_selection", "test"}:
            raise ValueError(
                "split name must be train, epoch_train, epoch_selection, or test"
            )
        return getattr(self, name)

    def as_dict(self) -> Dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            **{
                name: {"start": period.start, "end": period.end}
                for name, period in (
                    ("train", self.train),
                    ("epoch_train", self.epoch_train),
                    ("epoch_selection", self.epoch_selection),
                    ("test", self.test),
                )
            },
        }


TEMPORAL_EXPERIMENTS = {
    "early_to_late": TemporalSplit(
        scenario_id="early_to_late",
        train=DateRange("1980-10-01", "1995-09-30"),
        epoch_train=DateRange("1980-10-01", "1994-09-30"),
        epoch_selection=DateRange("1994-10-01", "1995-09-30"),
        test=DateRange("1995-10-01", "2010-09-30"),
    ),
    "late_to_early": TemporalSplit(
        scenario_id="late_to_early",
        train=DateRange("1995-10-01", "2010-09-30"),
        epoch_train=DateRange("1995-10-01", "2009-09-30"),
        epoch_selection=DateRange("2009-10-01", "2010-09-30"),
        test=DateRange("1980-10-01", "1995-09-30"),
    ),
}

EXPERIMENT_TEMPORAL_SPLIT = TEMPORAL_EXPERIMENTS["early_to_late"]


def get_temporal_split(scenario_id: str) -> TemporalSplit:
    try:
        return TEMPORAL_EXPERIMENTS[scenario_id]
    except KeyError as error:
        raise ValueError(
            f"Unknown scenario {scenario_id!r}; choose from {sorted(TEMPORAL_EXPERIMENTS)}"
        ) from error


def regional_basin_usage(
    fold_by_basin: Mapping[str, int], test_fold: int
) -> Dict[str, List[str]]:
    """Keep the existing basin folds independent of all temporal periods."""
    if test_fold not in range(1, 11):
        raise ValueError("test_fold must be in 1..10")
    training_basins = sorted(
        basin for basin, fold in fold_by_basin.items() if fold != test_fold
    )
    unseen_basins = sorted(
        basin for basin, fold in fold_by_basin.items() if fold == test_fold
    )
    if not training_basins or not unseen_basins:
        raise ValueError("Regional split produced an empty basin group")
    return {"train": training_basins, "test": unseen_basins}


def context_and_target_range(
    temporal_split: TemporalSplit,
    split_name: str,
    sequence_length: int,
    lead_days: int = 0,
) -> Tuple[Optional[pd.Timestamp], pd.Timestamp, pd.Timestamp]:
    """Return context and target bounds for row-based sequence construction."""
    if sequence_length <= 0 or lead_days < 0:
        raise ValueError("sequence_length must be positive and lead_days nonnegative")
    period = temporal_split.period(split_name)
    target_start, target_end = period.timestamps()
    # Evaluation may use earlier forcing rows to initialize the window.
    context_start = target_start if split_name in {"train", "epoch_train"} else None
    return context_start, target_start, target_end
