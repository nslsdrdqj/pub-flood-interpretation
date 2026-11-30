#!/usr/bin/env python3
"""Fit experiment scalers and transform basin data without modifying source CSVs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from workflow.experiment_splits import (
    EXPERIMENT_TEMPORAL_SPLIT,
    TEMPORAL_EXPERIMENTS,
    TemporalSplit,
    context_and_target_range,
    get_temporal_split,
    regional_basin_usage,
)


DEFAULT_DATA_DIR = Path(
    "sourceData"
)
DEFAULT_FOLDS_FILE = Path(
    "folds.csv"
)
DEFAULT_SCALERS_DIR = Path(
    "scalers"
)
DATE_COLUMN = "date"
TARGET_COLUMN = "Q"
AREA_FEATURE = "area_gages2"
TARGET_SOURCE_UNIT = "ft3/s"
TARGET_MODEL_UNIT = "mm/day"
CFS_TO_MM_DAY_PER_KM2 = 2.4465755455488
DYNAMIC_FEATURES = ["prcp", "tmean"]
BASIN_PATTERN = re.compile(r"^\d{8}$")
SCALER_VERSION = 5


class Moments:
    """Numerically stable per-feature population moments with NaN exclusion."""

    def __init__(self, size: int) -> None:
        self.count = np.zeros(size, dtype=np.int64)
        self.mean = np.zeros(size, dtype=np.float64)
        self.m2 = np.zeros(size, dtype=np.float64)

    def add(self, values: np.ndarray) -> None:
        if values.ndim != 2 or values.shape[1] != len(self.count):
            raise ValueError("Moment input shape does not match feature count")
        for index in range(values.shape[1]):
            finite = values[np.isfinite(values[:, index]), index]
            if finite.size == 0:
                continue
            count = int(finite.size)
            mean = float(finite.mean())
            m2 = float(((finite - mean) ** 2).sum())
            self._merge_column(index, count, mean, m2)

    def _merge_column(self, index: int, count: int, mean: float, m2: float) -> None:
        if count == 0:
            return
        if self.count[index] == 0:
            self.count[index] = count
            self.mean[index] = mean
            self.m2[index] = m2
            return
        total = self.count[index] + count
        delta = mean - self.mean[index]
        self.m2[index] += m2 + delta * delta * self.count[index] * count / total
        self.mean[index] += delta * count / total
        self.count[index] = total

    def merge(self, other: "Moments") -> None:
        if len(self.count) != len(other.count):
            raise ValueError("Cannot merge moments with different feature counts")
        for index in range(len(self.count)):
            self._merge_column(
                index,
                int(other.count[index]),
                float(other.mean[index]),
                float(other.m2[index]),
            )

    def result(self, names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        missing = [name for name, count in zip(names, self.count) if count == 0]
        if missing:
            raise ValueError(f"No finite training values for features: {missing}")
        std = np.sqrt(self.m2 / self.count)
        zero_std = [name for name, value in zip(names, std) if value < 1e-8]
        std[std < 1e-8] = 1.0
        return self.mean.copy(), std, zero_std


@dataclass(frozen=True)
class FoldScaler:
    version: int
    scenario_id: str
    fold_id: int
    method: str
    train_start: str
    train_end: str
    epoch_train_start: str
    epoch_train_end: str
    epoch_selection_start: str
    epoch_selection_end: str
    test_start: str
    test_end: str
    sequence_length: int
    lead_days: int
    source_columns: List[str]
    dynamic_features: List[str]
    static_features: List[str]
    target_feature: str
    target_source_unit: str
    target_model_unit: str
    target_conversion: str
    dynamic_mean_by_basin: Dict[str, List[float]]
    dynamic_std_by_basin: Dict[str, List[float]]
    static_mean: List[float]
    static_std: List[float]
    target_mean: float
    target_std: float
    training_basins: List[str]
    unseen_basins: List[str]
    excluded_basins: List[str]
    zero_std_dynamic_by_basin: Dict[str, List[str]]
    zero_std_static: List[str]
    zero_std_target: bool
    folds_sha256: str
    eligibility_file: str
    eligibility_sha256: str
    feature_order_sha256: str

    @property
    def expected_columns(self) -> List[str]:
        return list(self.source_columns)

    def save(self, path: Path) -> None:
        _atomic_write_text(
            path,
            json.dumps(asdict(self), ensure_ascii=False, indent=2, allow_nan=False),
        )

    @classmethod
    def load(cls, path: Path) -> "FoldScaler":
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        scaler = cls(**payload)
        if scaler.version != SCALER_VERSION:
            raise ValueError(
                f"Unsupported scaler version in {path}; regenerate version {SCALER_VERSION}"
            )
        if scaler.dynamic_features != DYNAMIC_FEATURES:
            raise ValueError(f"Expected dynamic features {DYNAMIC_FEATURES} in {path}")
        if (
            scaler.target_source_unit != TARGET_SOURCE_UNIT
            or scaler.target_model_unit != TARGET_MODEL_UNIT
        ):
            raise ValueError(f"Unexpected target units in {path}")
        if scaler.feature_order_sha256 != _feature_order_hash(scaler.source_columns):
            raise ValueError(f"Feature-order checksum mismatch in {path}")
        return scaler

    def transform_frame(self, frame: pd.DataFrame, basin_id: str) -> pd.DataFrame:
        basin_id = str(basin_id).zfill(8)
        _validate_column_order(frame.columns.tolist(), self.source_columns)
        if basin_id not in self.dynamic_mean_by_basin:
            raise KeyError(f"No basin-specific dynamic scaler for {basin_id}")
        result = frame.copy()
        dynamic_mean = np.asarray(self.dynamic_mean_by_basin[basin_id])
        dynamic_std = np.asarray(self.dynamic_std_by_basin[basin_id])
        dynamic_values = result[self.dynamic_features].to_numpy(dtype=np.float64)
        dynamic_values = np.where(np.isfinite(dynamic_values), dynamic_values, dynamic_mean)
        result[self.dynamic_features] = (dynamic_values - dynamic_mean) / dynamic_std

        static_mean = np.asarray(self.static_mean)
        static_values = result[self.static_features].to_numpy(dtype=np.float64)
        static_values = np.where(np.isfinite(static_values), static_values, static_mean)
        result[self.static_features] = (static_values - static_mean) / np.asarray(
            self.static_std
        )
        target_values = result[self.target_feature].to_numpy(dtype=np.float64)
        result[self.target_feature] = (target_values - self.target_mean) / self.target_std
        return result

    def inverse_target(self, standardized: np.ndarray) -> np.ndarray:
        return np.asarray(standardized) * self.target_std + self.target_mean

    def target_shap_to_raw_units(self, shap_values: np.ndarray) -> np.ndarray:
        return np.asarray(shap_values) * self.target_std


@dataclass
class PreparedBasin:
    basin_id: str
    fold_id: int
    dates: np.ndarray
    dynamic: np.ndarray
    static: Optional[np.ndarray]
    target: np.ndarray
    raw_target: np.ndarray
    dynamic_features: List[str]
    static_features: List[str]
    split_name: Optional[str]
    target_indices: np.ndarray
    input_start_indices: np.ndarray
    input_end_indices: np.ndarray


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}_", suffix=".tmp", dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(text + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _feature_order_hash(columns: Sequence[str]) -> str:
    payload = json.dumps(list(columns), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_column_order(actual: Sequence[str], expected: Sequence[str]) -> None:
    if list(actual) == list(expected):
        return
    missing = [name for name in expected if name not in actual]
    extra = [name for name in actual if name not in expected]
    if not missing and not extra:
        raise ValueError("Feature columns exist but their order is inconsistent")
    raise ValueError(f"Feature mismatch; missing={missing}, extra={extra}")


def discover_basin_files(data_dir: Path) -> Dict[str, Path]:
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    files = {
        path.stem: path
        for path in sorted(data_dir.glob("*.csv"))
        if BASIN_PATTERN.fullmatch(path.stem)
    }
    if not files:
        raise FileNotFoundError(f"No eight-digit basin CSV files found in {data_dir}")
    return files


def load_fold_table(folds_file: Path, basin_files: Dict[str, Path]) -> pd.DataFrame:
    folds_file = Path(folds_file)
    if not folds_file.is_file():
        raise FileNotFoundError(f"Folds file not found: {folds_file}")
    table = pd.read_csv(folds_file, dtype={"basin_id": str}, encoding="utf-8-sig")
    if not {"basin_id", "fold"}.issubset(table.columns):
        raise ValueError("folds.csv must contain basin_id and fold")
    table = table[["basin_id", "fold"]].copy()
    table["basin_id"] = table["basin_id"].str.strip().str.zfill(8)
    numeric_fold = pd.to_numeric(table["fold"], errors="raise")
    if (numeric_fold % 1 != 0).any():
        raise ValueError("Fold IDs must be integers")
    table["fold"] = numeric_fold.astype(int)
    if table["basin_id"].duplicated().any():
        raise ValueError("Duplicate basin IDs in folds.csv")
    if set(table["fold"]) != set(range(1, 11)):
        raise ValueError("folds.csv must preserve fold IDs 1 through 10")
    file_ids, fold_ids = set(basin_files), set(table["basin_id"])
    if not fold_ids.issubset(file_ids):
        raise ValueError(
            f"Basin coverage mismatch: missing files={sorted(fold_ids-file_ids)[:5]}, "
            f"available files={len(file_ids)}"
        )
    return table.sort_values("basin_id").reset_index(drop=True)


def infer_schema(path: Path) -> Tuple[List[str], List[str], List[str]]:
    columns = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist()
    if not columns or columns[0] != DATE_COLUMN or TARGET_COLUMN not in columns:
        raise ValueError(f"Expected date first and Q in columns: {path}")
    missing_dynamic = [name for name in DYNAMIC_FEATURES if name not in columns]
    if missing_dynamic:
        raise ValueError(f"Missing CAMELS dynamic features {missing_dynamic}: {path}")
    q_index = columns.index(TARGET_COLUMN)
    if any(columns.index(name) > q_index for name in DYNAMIC_FEATURES):
        raise ValueError(f"Dynamic features must occur before Q: {path}")
    static = columns[q_index + 1 :]
    if len(static) != 27:
        raise ValueError(f"Expected 27 CAMELS static attributes after Q, found {len(static)}")
    if AREA_FEATURE not in static:
        raise ValueError(f"Required drainage-area attribute {AREA_FEATURE} is missing: {path}")
    if len(columns) != len(set(columns)):
        raise ValueError(f"Duplicate feature names: {path}")
    return columns, list(DYNAMIC_FEATURES), static


def read_basin_frame(path: Path, expected_columns: Sequence[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={DATE_COLUMN: str}, encoding="utf-8-sig")
    _validate_column_order(frame.columns.tolist(), expected_columns)
    frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], errors="raise")
    if frame[DATE_COLUMN].duplicated().any():
        raise ValueError(f"Duplicate dates: {path}")
    frame = frame.sort_values(DATE_COLUMN).reset_index(drop=True)
    numeric_columns = list(expected_columns[1:])
    for name in numeric_columns:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    frame[numeric_columns] = frame[numeric_columns].replace([np.inf, -np.inf], np.nan)
    q_index = list(expected_columns).index(TARGET_COLUMN)
    for name in expected_columns[q_index + 1 :]:
        finite = frame[name].dropna().to_numpy(dtype=np.float64)
        if finite.size and not np.allclose(finite, finite[0], rtol=1e-5, atol=1e-6):
            raise ValueError(f"Static feature {name} varies over time: {path}")
    area_values = frame[AREA_FEATURE].dropna().to_numpy(dtype=np.float64)
    if area_values.size == 0 or not np.isfinite(area_values[0]) or area_values[0] <= 0:
        raise ValueError(f"Missing or nonpositive {AREA_FEATURE}: {path}")
    raw_q = frame[TARGET_COLUMN].to_numpy(dtype=np.float64, copy=True)
    negative_q = np.isfinite(raw_q) & (raw_q < 0)
    negative_dates = frame.loc[negative_q, DATE_COLUMN].to_numpy(dtype="datetime64[D]")
    raw_q[negative_q] = np.nan
    frame[TARGET_COLUMN] = raw_q * CFS_TO_MM_DAY_PER_KM2 / float(area_values[0])
    frame.attrs["negative_q_dates"] = negative_dates
    frame.attrs["target_source_unit"] = TARGET_SOURCE_UNIT
    frame.attrs["target_model_unit"] = TARGET_MODEL_UNIT
    return frame


def _static_row(frame: pd.DataFrame, static_features: Sequence[str]) -> np.ndarray:
    values = []
    for name in static_features:
        finite = frame[name].dropna()
        values.append(float(finite.iloc[0]) if not finite.empty else np.nan)
    return np.asarray(values, dtype=np.float64)[None, :]


def _window_indices(
    dates: np.ndarray,
    raw_target: np.ndarray,
    context_start: Optional[pd.Timestamp],
    target_start: pd.Timestamp,
    target_end: pd.Timestamp,
    sequence_length: int,
    lead_days: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build windows from retained rows; missing calendar dates are ignored."""
    if sequence_length <= 0 or lead_days < 0:
        raise ValueError("sequence_length must be positive and lead_days nonnegative")
    day_numbers = np.asarray(dates, dtype="datetime64[D]").astype(np.int64)
    if day_numbers.size != len(raw_target):
        raise ValueError("Dates and targets have different lengths")
    if day_numbers.size and np.any(np.diff(day_numbers) <= 0):
        raise ValueError("Dates must be unique and sorted")
    target_start_day = np.datetime64(target_start, "D").astype(np.int64)
    target_end_day = np.datetime64(target_end, "D").astype(np.int64)
    candidates = np.flatnonzero(
        (day_numbers >= target_start_day)
        & (day_numbers <= target_end_day)
        & np.isfinite(raw_target)
    )
    input_end = candidates - lead_days
    input_start = input_end - sequence_length + 1
    valid = input_start >= 0
    if context_start is not None and valid.any():
        context_day = np.datetime64(context_start, "D").astype(np.int64)
        valid[valid] &= day_numbers[input_start[valid]] >= context_day
    return (
        candidates[valid].astype(np.int64),
        input_start[valid].astype(np.int64),
        input_end[valid].astype(np.int64),
    )


def audit_and_save_basin_eligibility(
    data_dir: Path,
    folds_file: Path,
    output_file: Path,
    temporal_split: TemporalSplit = EXPERIMENT_TEMPORAL_SPLIT,
    sequence_length: int = 365,
    lead_days: int = 0,
) -> pd.DataFrame:
    basin_files = discover_basin_files(data_dir)
    fold_table = load_fold_table(folds_file, basin_files)
    basin_files = {
        basin_id: basin_files[basin_id] for basin_id in fold_table["basin_id"]
    }
    fold_by_basin = dict(zip(fold_table["basin_id"], fold_table["fold"]))
    columns, dynamic_features, _ = infer_schema(basin_files[fold_table.iloc[0]["basin_id"]])
    rows = []
    for number, basin_id in enumerate(sorted(basin_files), start=1):
        row = {
            "basin_id": basin_id,
            "fold": int(fold_by_basin[basin_id]),
            "eligible": False,
            "exclusion_reason": "",
            "total_rows": 0,
            "first_date": "",
            "last_date": "",
            "missing_calendar_days": 0,
            "negative_q_rows_total": 0,
            "negative_q_rows_train": 0,
            "negative_q_rows_epoch_selection": 0,
            "negative_q_rows_test": 0,
            "train_valid_targets": 0,
            "epoch_selection_valid_targets": 0,
            "test_valid_targets": 0,
        }
        try:
            frame = read_basin_frame(basin_files[basin_id], columns)
            negative_dates = np.asarray(
                frame.attrs.get("negative_q_dates", []), dtype="datetime64[D]"
            )
            row["negative_q_rows_total"] = int(negative_dates.size)
            for period_name in ("train", "epoch_selection", "test"):
                period = temporal_split.period(period_name)
                start = np.datetime64(period.start, "D")
                end = np.datetime64(period.end, "D")
                row[f"negative_q_rows_{period_name}"] = int(
                    np.sum((negative_dates >= start) & (negative_dates <= end))
                )
            dates = frame[DATE_COLUMN].to_numpy(dtype="datetime64[D]")
            raw_target = frame[TARGET_COLUMN].to_numpy(dtype=np.float64)
            row["total_rows"] = len(frame)
            if len(frame):
                row["first_date"] = str(frame[DATE_COLUMN].iloc[0].date())
                row["last_date"] = str(frame[DATE_COLUMN].iloc[-1].date())
                calendar_days = int((dates[-1] - dates[0]).astype(int)) + 1
                row["missing_calendar_days"] = calendar_days - len(frame)
            reasons = []
            train_start, train_end = temporal_split.train.timestamps()
            train_values = frame.loc[
                (frame[DATE_COLUMN] >= train_start) & (frame[DATE_COLUMN] <= train_end),
                dynamic_features,
            ].to_numpy(dtype=np.float64)
            if train_values.size == 0 or np.any(np.isfinite(train_values).sum(axis=0) == 0):
                reasons.append("missing_train_dynamic_feature")
            for split_name in ("train", "epoch_selection", "test"):
                context_start, target_start, target_end = context_and_target_range(
                    temporal_split, split_name, sequence_length, lead_days
                )
                target_indices, _, _ = _window_indices(
                    dates,
                    raw_target,
                    context_start,
                    target_start,
                    target_end,
                    sequence_length,
                    lead_days,
                )
                row[f"{split_name}_valid_targets"] = len(target_indices)
                # Formal experiments use a fixed 30-epoch schedule and have no
                # validation/epoch-selection split.  Keep the old diagnostic
                # count, but do not exclude an otherwise usable basin because
                # that legacy one-year period has no target observations.
                if len(target_indices) == 0 and split_name in {"train", "test"}:
                    reasons.append(f"no_{split_name}_window")
            row["eligible"] = not reasons
            row["exclusion_reason"] = ";".join(reasons)
        except Exception as error:
            row["exclusion_reason"] = (
                f"data_error:{type(error).__name__}:{str(error).replace(chr(10), ' ')}"
            )
        rows.append(row)
        if number % 25 == 0 or number == len(basin_files):
            print(f"[eligibility] {number}/{len(basin_files)} basins")
    table = pd.DataFrame(rows).sort_values("basin_id").reset_index(drop=True)
    _atomic_write_text(output_file, table.to_csv(index=False).rstrip("\n"))
    eligible_count = int(table["eligible"].sum())
    summary = {
        "scenario": temporal_split.as_dict(),
        "total_basins": int(len(table)),
        "eligible_basins": eligible_count,
        "excluded_basins": int(len(table) - eligible_count),
        "sequence_length": sequence_length,
        "lead_days": lead_days,
        "missing_date_rule": "compress retained rows; calendar gaps do not break windows",
        "target_source_unit": TARGET_SOURCE_UNIT,
        "target_model_unit": TARGET_MODEL_UNIT,
        "negative_q_rule": "all finite Q < 0 values are treated as missing before conversion",
        "basins_with_negative_q": int((table["negative_q_rows_total"] > 0).sum()),
        "negative_q_rows_total": int(table["negative_q_rows_total"].sum()),
        "negative_q_rows_train": int(table["negative_q_rows_train"].sum()),
        "negative_q_rows_epoch_selection": int(
            table["negative_q_rows_epoch_selection"].sum()
        ),
        "negative_q_rows_test": int(table["negative_q_rows_test"].sum()),
    }
    _atomic_write_text(
        Path(output_file).with_suffix(".summary.json"),
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
    )
    print(
        f"[eligibility summary] total={len(table)}, eligible={eligible_count}, "
        f"excluded={len(table)-eligible_count}, "
        f"negative_Q_basins={summary['basins_with_negative_q']}, "
        f"negative_Q_rows={summary['negative_q_rows_total']} "
        f"(train={summary['negative_q_rows_train']}, "
        f"selection={summary['negative_q_rows_epoch_selection']}, "
        f"test={summary['negative_q_rows_test']})"
    )
    return table


def fit_and_save_fold_scalers(
    data_dir: Path,
    folds_file: Path,
    scalers_dir: Path,
    temporal_split: TemporalSplit = EXPERIMENT_TEMPORAL_SPLIT,
    requested_folds: Sequence[int] = tuple(range(1, 11)),
    sequence_length: int = 365,
    lead_days: int = 0,
    eligibility_file: Optional[Path] = None,
) -> List[Path]:
    train_start, train_end = temporal_split.train.timestamps()
    basin_files = discover_basin_files(data_dir)
    fold_table = load_fold_table(folds_file, basin_files)
    basin_files = {
        basin_id: basin_files[basin_id] for basin_id in fold_table["basin_id"]
    }
    fold_by_basin = dict(zip(fold_table["basin_id"], fold_table["fold"]))
    columns, dynamic_features, static_features = infer_schema(
        basin_files[fold_table.iloc[0]["basin_id"]]
    )
    requested = sorted(set(int(fold) for fold in requested_folds))
    if not requested or not set(requested).issubset(range(1, 11)):
        raise ValueError("requested_folds must be within 1..10")
    scenario_dir = Path(scalers_dir) / temporal_split.scenario_id
    eligibility_path = Path(eligibility_file) if eligibility_file else (
        scenario_dir / f"basin_eligibility_seq{sequence_length}_lead{lead_days}.csv"
    )
    eligibility = audit_and_save_basin_eligibility(
        data_dir,
        folds_file,
        eligibility_path,
        temporal_split,
        sequence_length,
        lead_days,
    )
    eligible_basins = sorted(
        eligibility.loc[eligibility["eligible"], "basin_id"].astype(str)
    )
    excluded_basins = sorted(
        eligibility.loc[~eligibility["eligible"], "basin_id"].astype(str)
    )
    if not eligible_basins:
        raise ValueError("Eligibility audit excluded every basin")
    effective_folds = {basin: int(fold_by_basin[basin]) for basin in eligible_basins}
    if set(effective_folds.values()) != set(range(1, 11)):
        raise ValueError("Eligibility audit left at least one fold with no basins")

    dynamic_mean_by_basin: Dict[str, List[float]] = {}
    dynamic_std_by_basin: Dict[str, List[float]] = {}
    zero_dynamic_by_basin: Dict[str, List[str]] = {}
    target_by_fold = {fold: Moments(1) for fold in range(1, 11)}
    static_all = Moments(len(static_features))
    for number, basin_id in enumerate(sorted(basin_files), start=1):
        frame = read_basin_frame(basin_files[basin_id], columns)
        # Static attributes use all basins. Dynamic statistics are basin-specific
        # and use that basin's records from the training period.
        static_all.add(_static_row(frame, static_features))
        training = frame.loc[
            (frame[DATE_COLUMN] >= train_start) & (frame[DATE_COLUMN] <= train_end)
        ]
        dynamic = Moments(len(dynamic_features))
        dynamic.add(training[dynamic_features].to_numpy(dtype=np.float64))
        try:
            dynamic_mean, dynamic_std, zero_dynamic = dynamic.result(dynamic_features)
        except ValueError:
            if basin_id in eligible_basins:
                raise
            continue
        dynamic_mean_by_basin[basin_id] = dynamic_mean.tolist()
        dynamic_std_by_basin[basin_id] = dynamic_std.tolist()
        zero_dynamic_by_basin[basin_id] = zero_dynamic
        if basin_id in eligible_basins:
            target_by_fold[fold_by_basin[basin_id]].add(
                training[[TARGET_COLUMN]].to_numpy(dtype=np.float64)
            )
        if number % 25 == 0 or number == len(basin_files):
            print(f"[scaler scan] {number}/{len(basin_files)} basins")

    static_mean, static_std, zero_static = static_all.result(static_features)
    folds_digest = _sha256(folds_file)
    eligibility_digest = _sha256(eligibility_path)
    saved = []
    for test_fold in requested:
        usage = regional_basin_usage(effective_folds, test_fold)
        # Regional target scaling uses observed streamflow from the training folds.
        target = Moments(1)
        for fold_id in range(1, 11):
            if fold_id != test_fold:
                target.merge(target_by_fold[fold_id])
        target_mean, target_std, zero_target = target.result([TARGET_COLUMN])
        scaler = FoldScaler(
            version=SCALER_VERSION,
            scenario_id=temporal_split.scenario_id,
            fold_id=test_fold,
            method=(
                "dynamic: per basin on its train period; static: all basins; "
                "Q: cfs converted to mm/day by area_gages2, then nine regional "
                "training folds on train period"
            ),
            train_start=temporal_split.train.start,
            train_end=temporal_split.train.end,
            epoch_train_start=temporal_split.epoch_train.start,
            epoch_train_end=temporal_split.epoch_train.end,
            epoch_selection_start=temporal_split.epoch_selection.start,
            epoch_selection_end=temporal_split.epoch_selection.end,
            test_start=temporal_split.test.start,
            test_end=temporal_split.test.end,
            sequence_length=sequence_length,
            lead_days=lead_days,
            source_columns=list(columns),
            dynamic_features=list(dynamic_features),
            static_features=list(static_features),
            target_feature=TARGET_COLUMN,
            target_source_unit=TARGET_SOURCE_UNIT,
            target_model_unit=TARGET_MODEL_UNIT,
            target_conversion=(
                "Q_mm_day = Q_cfs * 2.4465755455488 / area_gages2_km2; "
                "finite Q < 0 is missing"
            ),
            dynamic_mean_by_basin=dynamic_mean_by_basin,
            dynamic_std_by_basin=dynamic_std_by_basin,
            static_mean=static_mean.tolist(),
            static_std=static_std.tolist(),
            target_mean=float(target_mean[0]),
            target_std=float(target_std[0]),
            training_basins=usage["train"],
            unseen_basins=usage["test"],
            excluded_basins=excluded_basins,
            zero_std_dynamic_by_basin=zero_dynamic_by_basin,
            zero_std_static=zero_static,
            zero_std_target=bool(zero_target),
            folds_sha256=folds_digest,
            eligibility_file=eligibility_path.name,
            eligibility_sha256=eligibility_digest,
            feature_order_sha256=_feature_order_hash(columns),
        )
        destination = scenario_dir / f"scaler_fold_{test_fold:02d}.json"
        scaler.save(destination)
        saved.append(destination)
        print(
            f"[saved] {temporal_split.scenario_id} fold {test_fold:02d}: "
            f"train={len(usage['train'])}, unseen={len(usage['test'])} -> {destination}"
        )
    return saved


class FoldDataProcessor:
    """Shared transformation path for training, prediction, and SHAP."""

    def __init__(
        self,
        data_dir: Path,
        folds_file: Path,
        scalers_dir: Path,
        temporal_split: TemporalSplit = EXPERIMENT_TEMPORAL_SPLIT,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.folds_file = Path(folds_file)
        self.scalers_dir = Path(scalers_dir)
        self.temporal_split = temporal_split
        self.basin_files = discover_basin_files(self.data_dir)
        self.fold_table = load_fold_table(self.folds_file, self.basin_files)
        self.basin_files = {
            basin_id: self.basin_files[basin_id]
            for basin_id in self.fold_table["basin_id"]
        }
        self.fold_by_basin = dict(zip(self.fold_table["basin_id"], self.fold_table["fold"]))
        self._scalers: Dict[int, FoldScaler] = {}

    def scaler_path(self, fold_id: int) -> Path:
        return self.scalers_dir / self.temporal_split.scenario_id / f"scaler_fold_{fold_id:02d}.json"

    def scaler(self, fold_id: int) -> FoldScaler:
        if fold_id not in self._scalers:
            path = self.scaler_path(fold_id)
            scaler = FoldScaler.load(path)
            if scaler.fold_id != fold_id or scaler.scenario_id != self.temporal_split.scenario_id:
                raise ValueError(f"Scaler experiment mismatch: {path}")
            if scaler.folds_sha256 != _sha256(self.folds_file):
                raise ValueError(f"folds.csv changed after scaler fitting: {path}")
            eligibility_path = path.parent / scaler.eligibility_file
            if scaler.eligibility_sha256 != _sha256(eligibility_path):
                raise ValueError(f"Eligibility manifest changed after scaler fitting: {path}")
            expected = {
                "train_start": self.temporal_split.train.start,
                "train_end": self.temporal_split.train.end,
                "epoch_train_start": self.temporal_split.epoch_train.start,
                "epoch_train_end": self.temporal_split.epoch_train.end,
                "epoch_selection_start": self.temporal_split.epoch_selection.start,
                "epoch_selection_end": self.temporal_split.epoch_selection.end,
                "test_start": self.temporal_split.test.start,
                "test_end": self.temporal_split.test.end,
            }
            mismatched = {
                name: (getattr(scaler, name), value)
                for name, value in expected.items()
                if getattr(scaler, name) != value
            }
            if mismatched:
                raise ValueError(f"Temporal split does not match {path}: {mismatched}")
            self._scalers[fold_id] = scaler
        return self._scalers[fold_id]

    def eligible_basins(self, sequence_length: int, lead_days: int = 0) -> List[str]:
        eligible: List[str] = []
        for fold_id in range(1, 11):
            scaler = self.scaler(fold_id)
            if scaler.sequence_length != sequence_length or scaler.lead_days != lead_days:
                raise ValueError(f"Window definition differs from scaler fold {fold_id:02d}")
            eligible.extend(scaler.unseen_basins)
        if len(eligible) != len(set(eligible)):
            raise ValueError("A basin appears in more than one unseen list")
        return sorted(eligible)

    def _prepare(self, basin_id: str, fold_id: int, include_static: bool) -> PreparedBasin:
        basin_id = str(basin_id).zfill(8)
        scaler = self.scaler(fold_id)
        frame = read_basin_frame(self.basin_files[basin_id], scaler.source_columns)
        # pandas may expose a read-only view here (notably with copy-on-write).
        # for_split() masks targets outside the requested period in-place, so
        # these arrays must be owned, writable copies.
        raw_target = frame[TARGET_COLUMN].to_numpy(dtype=np.float64, copy=True)
        transformed = scaler.transform_frame(frame, basin_id)
        static_values = None
        static_names: List[str] = []
        if include_static:
            static_values = _static_row(transformed, scaler.static_features)[0].astype(np.float32)
            static_names = list(scaler.static_features)
        return PreparedBasin(
            basin_id=basin_id,
            fold_id=fold_id,
            dates=transformed[DATE_COLUMN].to_numpy(dtype="datetime64[D]"),
            dynamic=transformed[scaler.dynamic_features].to_numpy(dtype=np.float32),
            static=static_values,
            target=transformed[TARGET_COLUMN].to_numpy(dtype=np.float32, copy=True),
            raw_target=raw_target,
            dynamic_features=list(scaler.dynamic_features),
            static_features=static_names,
            split_name=None,
            target_indices=np.empty(0, dtype=np.int64),
            input_start_indices=np.empty(0, dtype=np.int64),
            input_end_indices=np.empty(0, dtype=np.int64),
        )

    def for_split(
        self,
        basin_id: str,
        model_scope: str,
        split_name: str,
        sequence_length: int,
        regional_fold: Optional[int] = None,
        lead_days: int = 0,
        regional_seen_test: bool = False,
    ) -> PreparedBasin:
        basin_id = str(basin_id).zfill(8)
        if basin_id not in self.fold_by_basin:
            raise KeyError(f"Unknown basin ID: {basin_id}")
        self.temporal_split.period(split_name)
        basin_fold = int(self.fold_by_basin[basin_id])
        if model_scope == "regional":
            if regional_fold is None:
                raise ValueError("regional data requires regional_fold")
            scaler = self.scaler(regional_fold)
            if regional_seen_test:
                if split_name != "test":
                    raise ValueError("regional_seen_test is only valid for the test period")
                allowed = scaler.training_basins
            else:
                allowed = scaler.unseen_basins if split_name == "test" else scaler.training_basins
            if basin_id not in allowed:
                raise ValueError(
                    f"Basin {basin_id} is not allowed in Regional fold {regional_fold:02d} {split_name}"
                )
            fold_id, include_static = regional_fold, True
        elif model_scope == "local":
            fold_id, include_static = basin_fold, False
            scaler = self.scaler(fold_id)
            if basin_id not in scaler.unseen_basins:
                raise ValueError(f"Basin {basin_id} was excluded by the shared audit")
        else:
            raise ValueError("model_scope must be regional or local")
        if scaler.sequence_length != sequence_length or scaler.lead_days != lead_days:
            raise ValueError("Requested window definition does not match the saved scaler")

        prepared = self._prepare(basin_id, fold_id, include_static)
        context_start, target_start, target_end = context_and_target_range(
            self.temporal_split, split_name, sequence_length, lead_days
        )
        target_indices, input_start, input_end = _window_indices(
            prepared.dates,
            prepared.raw_target,
            context_start,
            target_start,
            target_end,
            sequence_length,
            lead_days,
        )
        if len(target_indices) == 0:
            raise ValueError(
                f"No eligible {split_name} targets with a {sequence_length}-row input window for {basin_id}"
            )
        dates = pd.DatetimeIndex(prepared.dates)
        target_mask = (dates >= target_start) & (dates <= target_end)
        prepared.target[~target_mask] = np.nan
        prepared.raw_target[~target_mask] = np.nan
        prepared.split_name = split_name
        prepared.target_indices = target_indices
        prepared.input_start_indices = input_start
        prepared.input_end_indices = input_end
        return prepared

    def regional(self, basin_id: str, regional_fold: int, split_name: str, sequence_length: int, lead_days: int = 0) -> PreparedBasin:
        return self.for_split(basin_id, "regional", split_name, sequence_length, regional_fold, lead_days)

    def local(self, basin_id: str, split_name: str, sequence_length: int, lead_days: int = 0) -> PreparedBasin:
        return self.for_split(basin_id, "local", split_name, sequence_length, lead_days=lead_days)

    def prediction(self, basin_id: str, model_scope: str, split_name: str, sequence_length: int, regional_fold: Optional[int] = None, lead_days: int = 0, regional_seen_test: bool = False) -> PreparedBasin:
        return self.for_split(
            basin_id, model_scope, split_name, sequence_length, regional_fold,
            lead_days, regional_seen_test
        )

    def shap(self, basin_id: str, model_scope: str, split_name: str, sequence_length: int, regional_fold: Optional[int] = None, lead_days: int = 0, regional_seen_test: bool = False) -> PreparedBasin:
        return self.prediction(
            basin_id, model_scope, split_name, sequence_length, regional_fold,
            lead_days, regional_seen_test
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=sorted(TEMPORAL_EXPERIMENTS), default="early_to_late")
    parser.add_argument("--fold", default="all", help="One fold ID (1-10) or all")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--folds-file", type=Path, default=DEFAULT_FOLDS_FILE)
    parser.add_argument("--scalers-dir", type=Path, default=DEFAULT_SCALERS_DIR)
    parser.add_argument("--sequence-length", type=int, default=365)
    parser.add_argument("--lead-days", type=int, default=0)
    parser.add_argument("--eligibility-file", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    requested = range(1, 11) if args.fold.lower() == "all" else [int(args.fold)]
    split = get_temporal_split(args.scenario)
    print(json.dumps(split.as_dict(), ensure_ascii=False, indent=2))
    fit_and_save_fold_scalers(
        args.data_dir,
        args.folds_file,
        args.scalers_dir,
        split,
        requested_folds=requested,
        sequence_length=args.sequence_length,
        lead_days=args.lead_days,
        eligibility_file=args.eligibility_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
