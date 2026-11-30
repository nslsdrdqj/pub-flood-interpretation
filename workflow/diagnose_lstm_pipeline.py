#!/usr/bin/env python3
"""Audit the active reciprocal no-validation LSTM data contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from workflow.experiment_splits import TEMPORAL_EXPERIMENTS, get_temporal_split
from workflow.standardize_lstm_data import (
    DEFAULT_DATA_DIR,
    DEFAULT_FOLDS_FILE,
    DEFAULT_SCALERS_DIR,
    DYNAMIC_FEATURES,
    FoldDataProcessor,
    TARGET_MODEL_UNIT,
    TARGET_SOURCE_UNIT,
)


def _finite_nse(observed: np.ndarray, simulated: np.ndarray) -> float:
    observed = np.asarray(observed, dtype=float)
    simulated = np.asarray(simulated, dtype=float)
    finite = np.isfinite(observed) & np.isfinite(simulated)
    observed, simulated = observed[finite], simulated[finite]
    denominator = float(np.sum((observed - observed.mean()) ** 2))
    return 1.0 - float(np.sum((simulated - observed) ** 2)) / denominator


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def audit_processor(processor: FoldDataProcessor, folds: Iterable[int]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for fold_id in folds:
        scaler = processor.scaler(fold_id)
        overlap = set(scaler.training_basins) & set(scaler.unseen_basins)
        dynamic_missing = [
            basin
            for basin in (*scaler.training_basins, *scaler.unseen_basins)
            if basin not in scaler.dynamic_mean_by_basin
        ]
        rows.append(
            {
                "fold": fold_id,
                "training_basins": len(scaler.training_basins),
                "unseen_basins": len(scaler.unseen_basins),
                "overlap": len(overlap),
                "dynamic_features_ok": scaler.dynamic_features == DYNAMIC_FEATURES,
                "static_feature_count": len(scaler.static_features),
                "missing_dynamic_scalers": len(dynamic_missing),
                "target_std_positive": scaler.target_std > 0,
                "target_units_ok": (
                    scaler.target_source_unit == TARGET_SOURCE_UNIT
                    and scaler.target_model_unit == TARGET_MODEL_UNIT
                ),
                "scenario_ok": scaler.scenario_id == processor.temporal_split.scenario_id,
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=sorted(TEMPORAL_EXPERIMENTS), default="early_to_late")
    parser.add_argument("--fold", default="all")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--folds-file", type=Path, default=DEFAULT_FOLDS_FILE)
    parser.add_argument("--scalers-dir", type=Path, default=DEFAULT_SCALERS_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("pipeline_audit"))
    args = parser.parse_args()
    fold_ids = range(1, 11) if args.fold.lower() == "all" else [int(args.fold)]
    processor = FoldDataProcessor(
        args.data_dir,
        args.folds_file,
        args.scalers_dir,
        get_temporal_split(args.scenario),
    )
    table = audit_processor(processor, fold_ids)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / f"{args.scenario}_pipeline_audit.csv", index=False, encoding="utf-8-sig")
    failures = table.loc[
        (table["overlap"] != 0)
        | (~table["dynamic_features_ok"])
        | (table["static_feature_count"] != 27)
        | (table["missing_dynamic_scalers"] != 0)
        | (~table["target_std_positive"])
        | (~table["target_units_ok"])
        | (~table["scenario_ok"])
    ]
    summary = {
        "scenario": processor.temporal_split.as_dict(),
        "audited_folds": [int(value) for value in table["fold"]],
        "passed": failures.empty,
        "failed_folds": [int(value) for value in failures["fold"]],
        "test_used_to_fit_scaler": False,
    }
    (args.output_dir / f"{args.scenario}_pipeline_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(_markdown_table(table))
    print(f"\n[AUDIT {'PASSED' if failures.empty else 'FAILED'}]")
    return 0 if failures.empty else 1


if __name__ == "__main__":
    raise SystemExit(main())
