#!/usr/bin/env python3
"""Fixed-epoch LSTM training and evaluation utilities."""

from __future__ import annotations

import csv
import json
import math
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from workflow.lstm_baseline import ModelConfig, StandardRainfallRunoffLSTM
from workflow.lstm_dataset import BasinWindowDataset
from workflow.standardize_lstm_data import FoldScaler


_RECOVERABLE_CSVS = {"training_log.csv", "epoch_calibration_log.csv"}
KRATZERT_2019_FIXED_EPOCHS = 30
KRATZERT_2019_LR_SCHEDULE = ((1, 1e-3), (11, 5e-4), (21, 1e-4))
KRATZERT_2019_STRATEGY_ID = "kratzert2019_fixed30_step_lr"


def kratzert2019_lr_for_epoch(epoch: int) -> float:
    """Return the predeclared Kratzert-2019 learning rate for an epoch."""
    if epoch <= 0:
        raise ValueError("epoch must be positive")
    learning_rate = KRATZERT_2019_LR_SCHEDULE[0][1]
    for start_epoch, candidate in KRATZERT_2019_LR_SCHEDULE:
        if epoch < start_epoch:
            break
        learning_rate = candidate
    return learning_rate


@dataclass(frozen=True)
class TrainingConfig:
    max_epochs: int = 200
    initial_lr: float = 1e-3
    batch_size: int = 256
    num_workers: int = 0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.max_epochs <= 0 or self.batch_size <= 0 or self.num_workers < 0:
            raise ValueError("Invalid epoch, batch-size, or worker count")
        if self.initial_lr <= 0:
            raise ValueError("initial_lr must be positive")


@dataclass
class EvaluationResult:
    loss: float
    mean_nse: float
    median_nse: float
    mean_kge: float
    median_kge: float
    basin_metrics: List[Dict[str, float | str | int]]
    predictions: List[Dict[str, float | str]]


def _replace_with_retry(temporary: Path, path: Path) -> None:
    for attempt in range(12):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(0.25)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def make_loader(dataset: BasinWindowDataset, config: TrainingConfig, shuffle: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=config.num_workers > 0,
        generator=generator if shuffle else None,
    )


def evaluate_model(
    model: StandardRainfallRunoffLSTM,
    loader: DataLoader,
    scaler: FoldScaler,
    device: torch.device,
    collect_predictions: bool = False,
    progress_label: Optional[str] = None,
) -> EvaluationResult:
    if not isinstance(loader.dataset, BasinWindowDataset):
        raise TypeError("Evaluation loader must use BasinWindowDataset")
    dataset = loader.dataset
    model.eval()
    observed_by_basin: List[List[np.ndarray]] = [[] for _ in dataset.basin_ids]
    simulated_by_basin: List[List[np.ndarray]] = [[] for _ in dataset.basin_ids]
    predictions: List[Dict[str, float | str]] = []
    squared_error_sum = 0.0
    sample_count = 0
    batches = tqdm(
        loader,
        desc=progress_label,
        leave=False,
        dynamic_ncols=True,
        disable=progress_label is None,
    )
    with torch.inference_mode():
        for batch in batches:
            dynamic = batch["dynamic"].to(device, non_blocking=True)
            static = batch["static"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            output = model(dynamic, static if static.shape[-1] else None)
            squared_error_sum += float(
                nn.functional.mse_loss(output, target, reduction="sum").item()
            )
            sample_count += target.numel()
            output_raw = scaler.inverse_target(output.squeeze(-1).cpu().numpy())
            target_raw = scaler.inverse_target(target.squeeze(-1).cpu().numpy())
            basin_indices = batch["basin_index"].cpu().numpy()
            date_days = batch["date_days"].cpu().numpy()
            for basin_index in np.unique(basin_indices):
                mask = basin_indices == basin_index
                observed_by_basin[int(basin_index)].append(target_raw[mask])
                simulated_by_basin[int(basin_index)].append(output_raw[mask])
            if collect_predictions:
                for basin_index, date_day, observed, simulated in zip(
                    basin_indices, date_days, target_raw, output_raw
                ):
                    predictions.append(
                        {
                            "basin_id": dataset.basin_ids[int(basin_index)],
                            "date": str(np.datetime64(int(date_day), "D")),
                            "Q_observed_mm_day": float(observed),
                            "Q_simulated_mm_day": float(simulated),
                        }
                    )
            batches.set_postfix(loss=f"{squared_error_sum/sample_count:.4f}")
    if sample_count == 0:
        raise ValueError("Evaluation dataset has no samples")

    basin_metrics: List[Dict[str, float | str | int]] = []
    for basin_id, observed_parts, simulated_parts in zip(
        dataset.basin_ids, observed_by_basin, simulated_by_basin
    ):
        if not observed_parts:
            continue
        observed = np.concatenate(observed_parts).astype(np.float64)
        simulated = np.concatenate(simulated_parts).astype(np.float64)
        basin_metrics.append(
            {
                "basin_id": basin_id,
                "n_samples": int(len(observed)),
                "NSE": nse(observed, simulated),
                "KGE": kge(observed, simulated),
            }
        )
    nse_values = np.asarray([row["NSE"] for row in basin_metrics], dtype=float)
    kge_values = np.asarray([row["KGE"] for row in basin_metrics], dtype=float)
    nse_values = nse_values[np.isfinite(nse_values)]
    kge_values = kge_values[np.isfinite(kge_values)]
    if nse_values.size == 0:
        raise ValueError("Evaluation has no basin with a finite NSE")
    return EvaluationResult(
        loss=squared_error_sum / sample_count,
        mean_nse=float(np.mean(nse_values)),
        median_nse=float(np.median(nse_values)),
        mean_kge=float(np.mean(kge_values)) if kge_values.size else math.nan,
        median_kge=float(np.median(kge_values)) if kge_values.size else math.nan,
        basin_metrics=basin_metrics,
        predictions=predictions,
    )


def _finite_pairs(observed: np.ndarray, simulated: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    observed = np.asarray(observed, dtype=np.float64)
    simulated = np.asarray(simulated, dtype=np.float64)
    finite = np.isfinite(observed) & np.isfinite(simulated)
    return observed[finite], simulated[finite]


def nse(observed: np.ndarray, simulated: np.ndarray) -> float:
    observed, simulated = _finite_pairs(observed, simulated)
    if observed.size < 2:
        return math.nan
    denominator = float(np.sum((observed - observed.mean()) ** 2))
    return 1.0 - float(np.sum((simulated - observed) ** 2)) / denominator if denominator > 0 else math.nan


def kge(observed: np.ndarray, simulated: np.ndarray) -> float:
    observed, simulated = _finite_pairs(observed, simulated)
    if observed.size < 2:
        return math.nan
    observed_std = float(np.std(observed))
    simulated_std = float(np.std(simulated))
    observed_mean = float(np.mean(observed))
    if observed_std <= 0 or simulated_std <= 0 or abs(observed_mean) < 1e-12:
        return math.nan
    correlation = float(np.corrcoef(observed, simulated)[0, 1])
    alpha = simulated_std / observed_std
    beta = float(np.mean(simulated)) / observed_mean
    return 1.0 - math.sqrt((correlation - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def _train_one_epoch(
    model: StandardRainfallRunoffLSTM,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    label: str,
) -> float:
    model.train()
    loss_function = nn.MSELoss()
    running_sum = 0.0
    running_count = 0
    batches = tqdm(loader, desc=label, leave=False, dynamic_ncols=True)
    for batch in batches:
        dynamic = batch["dynamic"].to(device, non_blocking=True)
        static = batch["static"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        output = model(dynamic, static if static.shape[-1] else None)
        loss = loss_function(output, target)
        loss.backward()
        optimizer.step()
        running_sum += float(loss.item()) * target.numel()
        running_count += target.numel()
        batches.set_postfix(train_loss=f"{running_sum/running_count:.4f}")
    if running_count == 0:
        raise ValueError("Training dataset has no samples")
    return running_sum / running_count


def calibrate_model_epochs(
    model: StandardRainfallRunoffLSTM,
    train_loader: DataLoader,
    selection_loader: DataLoader,
    scaler: FoldScaler,
    scaler_path: Path,
    output_dir: Path,
    config: TrainingConfig,
    run_metadata: Mapping[str, Any],
    progress_label: str,
) -> Tuple[int, List[Dict[str, float | int]]]:
    """Use only the 15th training year to select a fixed epoch count."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=config.initial_lr)
    best_epoch, best_mean_nse = 0, -math.inf
    history: List[Dict[str, float | int]] = []
    metadata = {
        **dict(run_metadata),
        "phase": "epoch_calibration_14_year_train_1_year_selection",
        "model_config": model.config.to_dict(),
        "training_config": asdict(config),
        "scaler_path": str(Path(scaler_path).resolve()),
    }
    _atomic_write_json(output_dir / "run_metadata.json", metadata)
    for epoch in range(1, config.max_epochs + 1):
        train_loss = _train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            f"{progress_label} | Epoch calibration {epoch}/{config.max_epochs}",
        )
        selection = evaluate_model(
            model,
            selection_loader,
            scaler,
            device,
            progress_label=f"{progress_label} | Epoch {epoch} | Selection year",
        )
        if selection.mean_nse > best_mean_nse:
            best_mean_nse = selection.mean_nse
            best_epoch = epoch
            tqdm.write(
                f"[EPOCH CANDIDATE] Epoch {epoch} | selection mean NSE={best_mean_nse:.3f}"
            )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "selection_loss": selection.loss,
            "selection_mean_NSE": selection.mean_nse,
            "selection_median_NSE": selection.median_nse,
            "selection_mean_KGE": selection.mean_kge,
            "selection_median_KGE": selection.median_kge,
            "best_epoch_so_far": best_epoch,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        _write_csv(output_dir / "epoch_calibration_log.csv", history)
        tqdm.write(
            f"{progress_label} | Epoch {epoch}/{config.max_epochs} | "
            f"train_loss={train_loss:.4f} | selection_NSE_mean={selection.mean_nse:.3f} | "
            f"selection_NSE_median={selection.median_nse:.3f} | best_epoch={best_epoch}"
        )
    _atomic_write_json(
        output_dir / "selected_epoch.json",
        {
            "selected_epoch": best_epoch,
            "selection_mean_NSE": best_mean_nse,
            "selection_rule": "maximum mean basin NSE on final training water year",
            "test_used": False,
        },
    )
    return best_epoch, history


def train_fixed_epochs(
    model: StandardRainfallRunoffLSTM,
    train_loader: DataLoader,
    scaler_path: Path,
    output_dir: Path,
    config: TrainingConfig,
    fixed_epochs: int,
    run_metadata: Mapping[str, Any],
    progress_label: str,
) -> Path:
    """Retrain from scratch on all 15 years and save only the final epoch."""
    if fixed_epochs <= 0:
        raise ValueError("fixed_epochs must be positive")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(
        model.parameters(), lr=kratzert2019_lr_for_epoch(1)
    )
    history: List[Dict[str, float | int]] = []
    metadata = {
        **dict(run_metadata),
        "phase": "final_full_15_year_training",
        "fixed_epochs": fixed_epochs,
        "training_strategy_id": KRATZERT_2019_STRATEGY_ID,
        "learning_rate_schedule": [
            {"start_epoch": epoch, "learning_rate": learning_rate}
            for epoch, learning_rate in KRATZERT_2019_LR_SCHEDULE
        ],
        "early_stopping": False,
        "checkpoint_rule": "final epoch only",
        "model_config": model.config.to_dict(),
        "training_config": asdict(config),
        "scaler_path": str(Path(scaler_path).resolve()),
        "test_used_for_selection": False,
    }
    _atomic_write_json(output_dir / "run_metadata.json", metadata)
    epochs = tqdm(
        range(1, fixed_epochs + 1),
        desc=f"{progress_label} | Model total",
        unit="epoch",
        dynamic_ncols=True,
    )
    for epoch in epochs:
        previous_lr = float(optimizer.param_groups[0]["lr"])
        current_lr = kratzert2019_lr_for_epoch(epoch)
        if current_lr != previous_lr:
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr
            tqdm.write(f"[LR REDUCED] {previous_lr:.1e} -> {current_lr:.1e}")
        train_loss = _train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            f"{progress_label} | Final epoch {epoch}/{fixed_epochs}",
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        _write_csv(output_dir / "training_log.csv", history)
        epochs.set_postfix(
            train_loss=f"{train_loss:.4f}",
            lr=f"{current_lr:.1e}",
        )
        tqdm.write(
            f"{progress_label} | Final epoch {epoch}/{fixed_epochs} | "
            f"train_loss={train_loss:.4f} | lr={current_lr:.1e}"
        )
    final_path = output_dir / "final_model.pt"
    _save_checkpoint(final_path, model, optimizer, fixed_epochs, metadata)
    return final_path


def train_select_on_test(
    model: StandardRainfallRunoffLSTM,
    train_loader: DataLoader,
    test_loader: DataLoader,
    scaler: FoldScaler,
    scaler_path: Path,
    output_dir: Path,
    config: TrainingConfig,
    run_metadata: Mapping[str, Any],
    progress_label: str,
) -> Path:
    """Exploratory run that explicitly uses Test median NSE for selection."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=config.initial_lr)
    best_epoch, best_median_nse = 0, -math.inf
    history: List[Dict[str, float | int]] = []
    metadata = {
        **dict(run_metadata),
        "phase": "exploratory_test_selected_training",
        "model_config": model.config.to_dict(),
        "training_config": asdict(config),
        "scaler_path": str(Path(scaler_path).resolve()),
        "test_used_for_selection": True,
        "selection_rule": "maximum median basin NSE on Test",
    }
    _atomic_write_json(output_dir / "run_metadata.json", metadata)
    final_path = output_dir / "final_model.pt"
    for epoch in range(1, config.max_epochs + 1):
        train_loss = _train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            f"{progress_label} | Epoch {epoch}/{config.max_epochs}",
        )
        test_result = evaluate_model(
            model,
            test_loader,
            scaler,
            device,
            progress_label=f"{progress_label} | Epoch {epoch} | Test selection",
        )
        finite_nse = np.asarray(
            [row["NSE"] for row in test_result.basin_metrics], dtype=float
        )
        finite_nse = finite_nse[np.isfinite(finite_nse)]
        if test_result.median_nse > best_median_nse:
            best_epoch = epoch
            best_median_nse = test_result.median_nse
            _save_checkpoint(
                final_path,
                model,
                optimizer,
                epoch,
                {**metadata, "selected_epoch": epoch},
            )
            tqdm.write(
                f"[TEST-SELECTED BEST] Epoch {epoch} | "
                f"Test median NSE={best_median_nse:.3f}"
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "test_loss": test_result.loss,
                "test_mean_NSE": test_result.mean_nse,
                "test_median_NSE": test_result.median_nse,
                "test_mean_KGE": test_result.mean_kge,
                "test_median_KGE": test_result.median_kge,
                "test_NSE_q05": float(np.quantile(finite_nse, 0.05)),
                "test_NSE_q25": float(np.quantile(finite_nse, 0.25)),
                "n_basins_NSE_below_0": int(np.sum(finite_nse < 0.0)),
                "n_basins_NSE_above_0_5": int(np.sum(finite_nse > 0.5)),
                "best_epoch_so_far": best_epoch,
                "best_test_median_NSE": best_median_nse,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        _write_csv(output_dir / "test_epoch_curve.csv", history)
        tqdm.write(
            f"{progress_label} | Epoch {epoch}/{config.max_epochs} | "
            f"train_loss={train_loss:.4f} | Test NSE median={test_result.median_nse:.3f} | "
            f"Test NSE mean={test_result.mean_nse:.3f} | best_epoch={best_epoch}"
        )
    _atomic_write_json(
        output_dir / "selected_epoch.json",
        {
            "selected_epoch": best_epoch,
            "test_median_NSE": best_median_nse,
            "selection_rule": "maximum median basin NSE on Test",
            "test_used": True,
            "warning": "Exploratory Test-selected model; not an unbiased Test estimate",
        },
    )
    return final_path


def load_final_model(
    checkpoint_path: Path, device: torch.device
) -> Tuple[StandardRainfallRunoffLSTM, Dict[str, Any]]:
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.name != "final_model.pt":
        raise ValueError("Test and SHAP must load final_model.pt")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = StandardRainfallRunoffLSTM(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def save_evaluation(result: EvaluationResult, output_dir: Path, prefix: str) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / f"{prefix}_basin_metrics.csv", result.basin_metrics)
    _write_csv(output_dir / f"{prefix}_predictions.csv", result.predictions)
    _atomic_write_json(
        output_dir / f"{prefix}_summary.json",
        {
            "loss": result.loss,
            "mean_NSE": result.mean_nse,
            "median_NSE": result.median_nse,
            "mean_KGE": result.mean_kge if math.isfinite(result.mean_kge) else None,
            "median_KGE": result.median_kge if math.isfinite(result.median_kge) else None,
        },
    )


def _save_checkpoint(
    path: Path,
    model: StandardRainfallRunoffLSTM,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metadata: Mapping[str, Any],
) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "model_config": model.config.to_dict(),
        "scaler_reference": metadata["scaler_path"],
        "fold_id": metadata.get("fold_id"),
        "basin_id": metadata.get("basin_id"),
        "random_seed": metadata["training_config"]["seed"],
        "run_metadata": dict(metadata),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=path.parent)
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        _replace_with_retry(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_csv(path: Path, rows: List[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=path.parent)
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        try:
            _replace_with_retry(temporary, path)
        except PermissionError:
            if path.name not in _RECOVERABLE_CSVS:
                raise
            recovery = path.with_name(f"{path.stem}_recovery{path.suffix}")
            _replace_with_retry(temporary, recovery)
            tqdm.write(f"[LOG FILE LOCKED] Latest log saved to {recovery.name}")
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=path.parent)
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _replace_with_retry(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
