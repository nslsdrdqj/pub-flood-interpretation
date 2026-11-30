#!/usr/bin/env python3
"""Read-only environment, data, fold, and scaler verification."""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from workflow.diagnose_lstm_pipeline import audit_processor
from workflow.experiment_splits import TEMPORAL_EXPERIMENTS, get_temporal_split
from workflow.prepare_lstm_data import DEFAULT_CAMELS_DIR, index_csv_files, read_camels_basin
from workflow.standardize_lstm_data import (
    DEFAULT_DATA_DIR,
    DEFAULT_FOLDS_FILE,
    DEFAULT_SCALERS_DIR,
    FoldDataProcessor,
    discover_basin_files,
    infer_schema,
    load_fold_table,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=sorted(TEMPORAL_EXPERIMENTS), default="early_to_late")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--camels-dir", type=Path, default=DEFAULT_CAMELS_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--folds-file", type=Path, default=DEFAULT_FOLDS_FILE)
    parser.add_argument("--scalers-dir", type=Path, default=DEFAULT_SCALERS_DIR)
    args = parser.parse_args()

    print(f"[Python] {sys.version.split()[0]} | {sys.executable}")
    print(f"[Platform] {platform.platform()}")
    print(f"[NumPy] {np.__version__} | [pandas] {pd.__version__}")
    try:
        import torch
    except Exception as error:
        raise RuntimeError(f"PyTorch import failed: {error}") from error
    print(f"[PyTorch] {torch.__version__}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment")
    print(f"[CUDA] {torch.version.cuda} | {torch.cuda.get_device_name(0)}")

    raw_files = index_csv_files(args.camels_dir)
    first_id = sorted(raw_files)[0]
    sample = read_camels_basin(raw_files[first_id])
    print(
        f"[Raw CAMELS] {len(raw_files)} basins | sample={first_id} | "
        f"rows={len(sample)} | columns={len(sample.columns)}"
    )

    if not args.data_dir.is_dir():
        print(f"[sourceData] not built yet: {args.data_dir}")
        print("[NEXT] Run python -m workflow.prepare_lstm_data")
        return 0
    basin_files = discover_basin_files(args.data_dir)
    fold_table = load_fold_table(args.folds_file, basin_files)
    selected_ids = set(fold_table["basin_id"])
    extra_ids = set(basin_files) - selected_ids
    columns, dynamic, static = infer_schema(basin_files[fold_table.iloc[0]["basin_id"]])
    print(
        f"[sourceData] selected={len(selected_ids)} basins | ignored_extra={len(extra_ids)} | "
        f"dynamics={dynamic} | static_count={len(static)} | columns={len(columns)}"
    )

    scaler_path = args.scalers_dir / args.scenario / f"scaler_fold_{args.fold:02d}.json"
    if not scaler_path.is_file():
        print(f"[Scaler] not built yet: {scaler_path}")
        print("[NEXT] Run python -m workflow.standardize_lstm_data")
        return 0
    processor = FoldDataProcessor(
        args.data_dir,
        args.folds_file,
        args.scalers_dir,
        get_temporal_split(args.scenario),
    )
    audit = audit_processor(processor, [args.fold])
    print(audit.to_string(index=False))
    passed = bool((
        (audit["overlap"].eq(0))
        & audit["dynamic_features_ok"]
        & audit["static_feature_count"].eq(27)
        & audit["missing_dynamic_scalers"].eq(0)
        & audit["target_std_positive"]
        & audit["target_units_ok"]
        & audit["scenario_ok"]
    ).all())
    if not passed:
        raise RuntimeError("Scaler/data contract audit failed")
    print("[VERIFY PASSED]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
