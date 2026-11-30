#!/usr/bin/env python3
"""Run the reciprocal Regional/Local LSTM experiments without a test-selected epoch."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from tqdm.auto import tqdm

from workflow.experiment_splits import TEMPORAL_EXPERIMENTS, get_temporal_split
from workflow.lstm_baseline import ModelConfig, ShapForwardWrapper, StandardRainfallRunoffLSTM
from workflow.lstm_dataset import BasinWindowDataset
from workflow.lstm_training import (
    KRATZERT_2019_FIXED_EPOCHS,
    KRATZERT_2019_LR_SCHEDULE,
    KRATZERT_2019_STRATEGY_ID,
    TrainingConfig,
    calibrate_model_epochs,
    evaluate_model,
    load_final_model,
    make_loader,
    save_evaluation,
    set_random_seed,
    train_fixed_epochs,
    train_select_on_test,
)
from workflow.standardize_lstm_data import (
    DEFAULT_DATA_DIR,
    DEFAULT_FOLDS_FILE,
    DEFAULT_SCALERS_DIR,
    FoldDataProcessor,
)


DEFAULT_RUNS_DIR = Path(
    "runs"
)
EXPECTED_DYNAMIC_FEATURES = ["prcp", "tmean"]
EXPECTED_STATIC_FEATURES = 27


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=[
            "smoke",
            "regional",
            "regional-all",
            "regional-seen-test",
            "local",
            "regional-test-select",
        ],
    )
    parser.add_argument("--scenario", choices=sorted(TEMPORAL_EXPERIMENTS), default="early_to_late")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument(
        "--seen-fold",
        type=int,
        help="For regional-seen-test: one training fold to evaluate on the Test period",
    )
    parser.add_argument("--basins", nargs="*", help="Local basin IDs; default is the selected fold")
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--sequence-length", type=int, default=365)
    parser.add_argument("--lead-days", type=int, default=0)
    parser.add_argument("--calibration-max-epochs", type=int, default=200)
    parser.add_argument(
        "--fixed-epochs",
        type=int,
        help="Formal runs require 30; retained only for command compatibility",
    )
    parser.add_argument("--initial-lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--folds-file", type=Path, default=DEFAULT_FOLDS_FILE)
    parser.add_argument("--scalers-dir", type=Path, default=DEFAULT_SCALERS_DIR)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--smoke-train-basins", type=int, default=2)
    parser.add_argument("--smoke-local-basins", type=int, default=3)
    parser.add_argument("--smoke-epochs", type=int, default=2)
    parser.add_argument("--test-selection-epochs", type=int, default=37)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _training_config(args: argparse.Namespace, smoke: bool) -> TrainingConfig:
    return TrainingConfig(
        max_epochs=args.smoke_epochs if smoke else KRATZERT_2019_FIXED_EPOCHS,
        initial_lr=args.initial_lr,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )


def _dataset(
    processor: FoldDataProcessor,
    basin_ids: Sequence[str],
    scope: str,
    split_name: str,
    args: argparse.Namespace,
    fold_id: Optional[int],
    regional_seen_test: bool = False,
) -> BasinWindowDataset:
    dataset = BasinWindowDataset(
        processor=processor,
        basin_ids=basin_ids,
        model_scope=scope,
        split_name=split_name,
        sequence_length=args.sequence_length,
        regional_fold=fold_id,
        lead_days=args.lead_days,
        regional_seen_test=regional_seen_test,
    )
    if dataset.dynamic_features != EXPECTED_DYNAMIC_FEATURES:
        raise ValueError(
            f"Expected dynamic features {EXPECTED_DYNAMIC_FEATURES}, found {dataset.dynamic_features}"
        )
    expected_static = EXPECTED_STATIC_FEATURES if scope == "regional" else 0
    if len(dataset.static_features) != expected_static:
        raise ValueError(f"Expected {expected_static} static features, found {len(dataset.static_features)}")
    return dataset


def _model(dataset: BasinWindowDataset, args: argparse.Namespace, regional: bool) -> StandardRainfallRunoffLSTM:
    config = ModelConfig(
        dynamic_input_size=len(dataset.dynamic_features),
        static_input_size=len(dataset.static_features) if regional else 0,
        hidden_size=args.hidden_size,
        dropout=args.dropout,
    )
    set_random_seed(args.seed)
    return StandardRainfallRunoffLSTM(config).to(torch.device(args.device))


def _metadata(
    processor: FoldDataProcessor,
    scaler,
    args: argparse.Namespace,
    scope: str,
    fold_id: int,
    train_basins: Sequence[str],
    test_basins: Sequence[str],
    basin_id: Optional[str] = None,
) -> Dict[str, object]:
    return {
        "model_scope": scope,
        "scenario_id": processor.temporal_split.scenario_id,
        "temporal_split": processor.temporal_split.as_dict(),
        "fold_id": fold_id,
        "basin_id": basin_id,
        "training_basins": list(train_basins),
        "unseen_test_basins": list(test_basins),
        "training_strategy_id": KRATZERT_2019_STRATEGY_ID,
        "training_strategy": (
            "Kratzert2019: fixed 30 epochs; lr 1e-3 for epochs 1-10, "
            "5e-4 for 11-20, 1e-4 for 21-30; no early stopping; final epoch"
        ),
        "learning_rate_schedule": [
            {"start_epoch": epoch, "learning_rate": learning_rate}
            for epoch, learning_rate in KRATZERT_2019_LR_SCHEDULE
        ],
        "early_stopping": False,
        "sequence_length": args.sequence_length,
        "lead_days": args.lead_days,
        "dynamic_features": list(scaler.dynamic_features),
        "static_features": list(scaler.static_features) if scope == "regional" else [],
        "target_source_unit": scaler.target_source_unit,
        "target_model_unit": scaler.target_model_unit,
        "target_conversion": scaler.target_conversion,
        "missing_date_rule": "calendar gaps compressed into adjacent retained rows",
        "eligibility_sha256": scaler.eligibility_sha256,
    }


def _selected_epoch_file(base_dir: Path) -> Path:
    return Path(base_dir) / "epoch_calibration" / "selected_epoch.json"


def _read_selected_epoch(path: Path) -> int:
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    epoch = int(payload["selected_epoch"])
    if epoch <= 0 or payload.get("test_used") is not False:
        raise ValueError(f"Invalid epoch calibration record: {path}")
    return epoch


def _fixed_checkpoint_valid(final_path: Path, expected_epoch: int) -> bool:
    if not final_path.is_file():
        return False
    try:
        checkpoint = torch.load(final_path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    metadata = checkpoint.get("run_metadata", {})
    return (
        int(checkpoint.get("epoch", -1)) == expected_epoch
        and metadata.get("training_strategy_id") == KRATZERT_2019_STRATEGY_ID
        and metadata.get("checkpoint_rule") == "final epoch only"
    )


def _test_outputs_cover(output_dir: Path, expected_basins: Sequence[str]) -> bool:
    summary_path = output_dir / "test_summary.json"
    metrics_path = output_dir / "test_basin_metrics.csv"
    if not summary_path.is_file() or not metrics_path.is_file():
        return False
    try:
        with metrics_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        evaluated = {str(row["basin_id"]).zfill(8) for row in rows}
    except (KeyError, OSError, csv.Error):
        return False
    return evaluated == {str(basin).zfill(8) for basin in expected_basins}


def run_regional(
    processor: FoldDataProcessor,
    fold_id: int,
    args: argparse.Namespace,
    smoke: bool,
    run_test: bool = True,
) -> Path:
    scaler = processor.scaler(fold_id)
    training_basins = list(scaler.training_basins)
    unseen_basins = list(scaler.unseen_basins)
    if smoke:
        training_basins = training_basins[: args.smoke_train_basins]
        unseen_basins = unseen_basins[:1]
    output_dir = (
        args.runs_dir
        / processor.temporal_split.scenario_id
        / ("smoke" if smoke else "regional")
        / f"fold_{fold_id:02d}"
    )
    final_path = output_dir / "final_model.pt"
    fixed_epochs = args.smoke_epochs if smoke else KRATZERT_2019_FIXED_EPOCHS
    config = _training_config(args, smoke)
    if args.resume and _fixed_checkpoint_valid(final_path, fixed_epochs):
        if not run_test or _test_outputs_cover(output_dir, unseen_basins):
            tqdm.write(f"[RESUME] Regional fold {fold_id:02d} already complete")
            return final_path
        tqdm.write(
            f"[RESUME] Regional fold {fold_id:02d} checkpoint is valid; "
            "refreshing Test outputs only"
        )
        test_dataset = _dataset(
            processor, unseen_basins, "regional", "test", args, fold_id
        )
        _test_final_checkpoint(
            final_path,
            test_dataset,
            scaler,
            config,
            torch.device(args.device),
            output_dir,
        )
        return final_path
    scaler_path = processor.scaler_path(fold_id)
    metadata = _metadata(
        processor, scaler, args, "regional", fold_id, training_basins, unseen_basins
    )

    full_train = _dataset(processor, training_basins, "regional", "train", args, fold_id)
    final_path = train_fixed_epochs(
        _model(full_train, args, regional=True),
        make_loader(full_train, config, shuffle=True),
        scaler_path,
        output_dir,
        config,
        fixed_epochs,
        {**metadata, "final_epoch": fixed_epochs},
        f"Regional | Fold {fold_id}/10",
    )
    if run_test:
        test_dataset = _dataset(processor, unseen_basins, "regional", "test", args, fold_id)
        _test_final_checkpoint(final_path, test_dataset, scaler, config, torch.device(args.device), output_dir)
    return final_path


def run_all_regional(processor: FoldDataProcessor, args: argparse.Namespace) -> List[Path]:
    results = []
    with tqdm(range(1, 11), desc="Regional total", unit="fold", dynamic_ncols=True) as progress:
        for fold_id in progress:
            progress.set_postfix_str(f"current_fold={fold_id:02d}")
            results.append(run_regional(processor, fold_id, args, smoke=False))
    return results


def run_regional_seen_test(
    processor: FoldDataProcessor,
    regional_fold_id: int,
    seen_fold_id: int,
    args: argparse.Namespace,
) -> Path:
    """Evaluate an existing Regional model on one fold used during its training."""
    if not 1 <= seen_fold_id <= 10:
        raise ValueError("--seen-fold must be in 1..10")
    if seen_fold_id == regional_fold_id:
        raise ValueError("--seen-fold must differ from the Regional held-out --fold")

    scaler = processor.scaler(regional_fold_id)
    seen_basins = [
        basin
        for basin in scaler.training_basins
        if int(processor.fold_by_basin[basin]) == seen_fold_id
    ]
    if not seen_basins:
        raise ValueError(
            f"Regional fold {regional_fold_id:02d} has no training basins in fold {seen_fold_id:02d}"
        )

    regional_dir = (
        args.runs_dir
        / processor.temporal_split.scenario_id
        / "regional"
        / f"fold_{regional_fold_id:02d}"
    )
    final_path = regional_dir / "final_model.pt"
    if not _fixed_checkpoint_valid(final_path, KRATZERT_2019_FIXED_EPOCHS):
        raise FileNotFoundError(
            f"A valid fixed-30 Regional checkpoint is required: {final_path}"
        )
    checkpoint = torch.load(final_path, map_location="cpu", weights_only=False)
    metadata = checkpoint.get("run_metadata", {})
    if (
        int(metadata.get("fold_id", -1)) != regional_fold_id
        or metadata.get("scenario_id") != processor.temporal_split.scenario_id
    ):
        raise ValueError(f"Regional checkpoint metadata does not match this evaluation: {final_path}")

    output_dir = regional_dir / f"seen_test_fold_{seen_fold_id:02d}"
    if args.resume and _test_outputs_cover(output_dir, seen_basins):
        tqdm.write(
            f"[RESUME] Regional fold {regional_fold_id:02d} seen-test fold "
            f"{seen_fold_id:02d} already complete"
        )
        return output_dir

    test_dataset = _dataset(
        processor,
        seen_basins,
        "regional",
        "test",
        args,
        regional_fold_id,
        regional_seen_test=True,
    )
    _test_final_checkpoint(
        final_path,
        test_dataset,
        scaler,
        _training_config(args, smoke=False),
        torch.device(args.device),
        output_dir,
    )
    (output_dir / "evaluation_scope.json").write_text(
        json.dumps(
            {
                "evaluation_type": "regional_seen_basin_temporal_test",
                "regional_fold": regional_fold_id,
                "seen_fold": seen_fold_id,
                "n_basins": len(seen_basins),
                "basin_ids": seen_basins,
                "test_period": {
                    "start": processor.temporal_split.test.start,
                    "end": processor.temporal_split.test.end,
                },
                "checkpoint": str(final_path.resolve()),
                "warning": (
                    "These basins were used during Regional training on the train period; "
                    "this is not unseen-basin spatial generalization."
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return output_dir


def run_regional_test_selection(
    processor: FoldDataProcessor, fold_id: int, args: argparse.Namespace
) -> Path:
    """Train once and select an exploratory checkpoint directly on Test."""
    scaler = processor.scaler(fold_id)
    training_basins = list(scaler.training_basins)
    unseen_basins = list(scaler.unseen_basins)
    output_dir = (
        args.runs_dir
        / processor.temporal_split.scenario_id
        / "test_selected"
        / "regional"
        / f"fold_{fold_id:02d}"
    )
    final_path = output_dir / "final_model.pt"
    if args.resume and final_path.is_file() and (output_dir / "test_summary.json").is_file():
        tqdm.write(f"[RESUME] Test-selected Regional fold {fold_id:02d} already complete")
        return final_path
    config = TrainingConfig(
        max_epochs=args.test_selection_epochs,
        initial_lr=args.initial_lr,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    full_train = _dataset(processor, training_basins, "regional", "train", args, fold_id)
    test_dataset = _dataset(processor, unseen_basins, "regional", "test", args, fold_id)
    scaler_path = processor.scaler_path(fold_id)
    metadata = _metadata(
        processor, scaler, args, "regional", fold_id, training_basins, unseen_basins
    )
    final_path = train_select_on_test(
        _model(full_train, args, regional=True),
        make_loader(full_train, config, shuffle=True),
        make_loader(test_dataset, config, shuffle=False),
        scaler,
        scaler_path,
        output_dir,
        config,
        metadata,
        f"Regional Test-selected | Fold {fold_id}/10",
    )
    _test_final_checkpoint(
        final_path,
        test_dataset,
        scaler,
        config,
        torch.device(args.device),
        output_dir,
    )
    return final_path


def _write_local_epoch_summary(path: Path, rows: List[Dict[str, float | int]], selected_epoch: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / "aggregate_epoch_curve.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.write_text(
        json.dumps(
            {
                "selected_epoch": selected_epoch,
                "selection_rule": "maximum mean NSE across local basin selection years",
                "test_used": False,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


def _calibrate_local_epochs(
    processor: FoldDataProcessor,
    basin_ids: Sequence[str],
    args: argparse.Namespace,
    smoke: bool,
    calibration_dir: Path,
) -> int:
    config = _training_config(args, smoke)
    curves: List[List[Dict[str, float | int]]] = []
    for number, basin_id in enumerate(
        tqdm(basin_ids, desc="Local epoch calibration", unit="basin", dynamic_ncols=True), start=1
    ):
        fold_id = int(processor.fold_by_basin[basin_id])
        scaler = processor.scaler(fold_id)
        epoch_train = _dataset(processor, [basin_id], "local", "epoch_train", args, None)
        epoch_selection = _dataset(processor, [basin_id], "local", "epoch_selection", args, None)
        metadata = _metadata(
            processor, scaler, args, "local", fold_id, [basin_id], [basin_id], basin_id
        )
        _, history = calibrate_model_epochs(
            _model(epoch_train, args, regional=False),
            make_loader(epoch_train, config, shuffle=True),
            make_loader(epoch_selection, config, shuffle=False),
            scaler,
            processor.scaler_path(fold_id),
            calibration_dir / basin_id,
            config,
            metadata,
            f"Local calibration {number}/{len(basin_ids)} | {basin_id}",
        )
        curves.append(history)
    aggregate = []
    for epoch_index in range(config.max_epochs):
        values = np.asarray(
            [curve[epoch_index]["selection_mean_NSE"] for curve in curves], dtype=float
        )
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            raise ValueError(f"No finite Local selection NSE at epoch {epoch_index + 1}")
        aggregate.append(
            {
                "epoch": epoch_index + 1,
                "mean_selection_NSE": float(np.mean(finite)),
                "median_selection_NSE": float(np.median(finite)),
                "n_basins": int(finite.size),
            }
        )
    selected_epoch = int(max(aggregate, key=lambda row: row["mean_selection_NSE"])["epoch"])
    _write_local_epoch_summary(calibration_dir / "selected_epoch.json", aggregate, selected_epoch)
    tqdm.write(f"[LOCAL FIXED EPOCH] {selected_epoch} (selected without Test)")
    return selected_epoch


def run_local(
    processor: FoldDataProcessor,
    basin_ids: Sequence[str],
    args: argparse.Namespace,
    smoke: bool,
    run_test: bool = True,
) -> List[Path]:
    requested = [str(basin).zfill(8) for basin in basin_ids]
    invalid = [
        basin
        for basin in requested
        if basin not in processor.fold_by_basin
        or basin not in processor.scaler(int(processor.fold_by_basin[basin])).unseen_basins
    ]
    if invalid:
        raise ValueError(f"Unknown or excluded Local basins: {invalid[:10]}")
    base_dir = args.runs_dir / processor.temporal_split.scenario_id / ("smoke_local" if smoke else "local")
    fixed_epochs = args.smoke_epochs if smoke else KRATZERT_2019_FIXED_EPOCHS

    config = _training_config(args, smoke)
    results: List[Path] = []
    for number, basin_id in enumerate(
        tqdm(requested, desc="Local total", unit="basin", dynamic_ncols=True), start=1
    ):
        fold_id = int(processor.fold_by_basin[basin_id])
        scaler = processor.scaler(fold_id)
        output_dir = base_dir / basin_id
        final_path = output_dir / "final_model.pt"
        if args.resume and _fixed_checkpoint_valid(final_path, fixed_epochs):
            if not run_test or _test_outputs_cover(output_dir, [basin_id]):
                results.append(final_path)
                continue
            tqdm.write(
                f"[RESUME] Local {basin_id} checkpoint is valid; "
                "refreshing Test outputs only"
            )
            test_dataset = _dataset(
                processor, [basin_id], "local", "test", args, None
            )
            _test_final_checkpoint(
                final_path,
                test_dataset,
                scaler,
                config,
                torch.device(args.device),
                output_dir,
            )
            results.append(final_path)
            continue
        full_train = _dataset(processor, [basin_id], "local", "train", args, None)
        metadata = _metadata(
            processor, scaler, args, "local", fold_id, [basin_id], [basin_id], basin_id
        )
        final_path = train_fixed_epochs(
            _model(full_train, args, regional=False),
            make_loader(full_train, config, shuffle=True),
            processor.scaler_path(fold_id),
            output_dir,
            config,
            fixed_epochs,
            {**metadata, "final_epoch": fixed_epochs},
            f"Local {number}/{len(requested)} | {basin_id}",
        )
        if run_test:
            test_dataset = _dataset(processor, [basin_id], "local", "test", args, None)
            _test_final_checkpoint(final_path, test_dataset, scaler, config, torch.device(args.device), output_dir)
        results.append(final_path)
    return results


def _test_final_checkpoint(
    final_path: Path,
    test_dataset: BasinWindowDataset,
    scaler,
    config: TrainingConfig,
    device: torch.device,
    output_dir: Path,
) -> None:
    model, checkpoint = load_final_model(final_path, device)
    test_loader = make_loader(test_dataset, config, shuffle=False)
    result = evaluate_model(
        model,
        test_loader,
        scaler,
        device,
        collect_predictions=True,
        progress_label="Test (final_model.pt; evaluation only)",
    )
    save_evaluation(result, output_dir, "test")
    batch = next(iter(test_loader))
    shap_model = ShapForwardWrapper(model)
    dynamic = batch["dynamic"][:1].to(device).detach().requires_grad_(True)
    static = batch["static"][:1].to(device).detach()
    if static.shape[-1]:
        static = static.requires_grad_(True)
        gradients = torch.autograd.grad(shap_model(dynamic, static).sum(), (dynamic, static))
        static_shape = list(gradients[1].shape)
    else:
        gradients = torch.autograd.grad(shap_model(dynamic, None).sum(), dynamic)
        static_shape = []
    check = {
        "checkpoint": str(final_path.resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "dynamic_input_shape": list(dynamic.shape),
        "dynamic_gradient_shape": list(gradients[0].shape),
        "static_gradient_shape": static_shape,
        "finite_gradients": bool(all(torch.isfinite(value).all().item() for value in gradients)),
    }
    (output_dir / "shap_interface_check.json").write_text(
        json.dumps(check, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    if not 1 <= args.fold <= 10:
        raise ValueError("--fold must be in 1..10")
    if args.mode == "regional-seen-test" and args.seen_fold is None:
        raise ValueError("regional-seen-test requires --seen-fold")
    if args.fixed_epochs is not None and args.fixed_epochs <= 0:
        raise ValueError("--fixed-epochs must be positive")
    if (
        args.mode in {"regional", "regional-all", "local"}
        and args.fixed_epochs is not None
        and args.fixed_epochs != KRATZERT_2019_FIXED_EPOCHS
    ):
        raise ValueError("Formal training uses exactly --fixed-epochs 30")
    if (
        args.mode in {"regional", "regional-all", "local", "smoke"}
        and args.initial_lr != 1e-3
    ):
        raise ValueError("The Kratzert-2019 fixed schedule requires --initial-lr 1e-3")
    if args.test_selection_epochs <= 0:
        raise ValueError("--test-selection-epochs must be positive")
    split = get_temporal_split(args.scenario)
    processor = FoldDataProcessor(args.data_dir, args.folds_file, args.scalers_dir, split)
    if args.mode == "regional":
        run_regional(processor, args.fold, args, smoke=False)
    elif args.mode == "regional-all":
        run_all_regional(processor, args)
    elif args.mode == "regional-seen-test":
        run_regional_seen_test(processor, args.fold, args.seen_fold, args)
    elif args.mode == "regional-test-select":
        run_regional_test_selection(processor, args.fold, args)
    elif args.mode == "local":
        basin_ids = args.basins or processor.scaler(args.fold).unseen_basins
        run_local(processor, basin_ids, args, smoke=False)
    else:
        run_regional(processor, args.fold, args, smoke=True)
        default_local = processor.scaler(args.fold).unseen_basins[: args.smoke_local_basins]
        run_local(processor, args.basins or default_local, args, smoke=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
