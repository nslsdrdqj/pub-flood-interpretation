#!/usr/bin/env python3
"""Expected-Gradients attribution for observed flood-peak prediction windows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from workflow.experiment_splits import TEMPORAL_EXPERIMENTS, get_temporal_split
from workflow.lstm_baseline import ShapForwardWrapper
from workflow.lstm_dataset import BasinWindowDataset
from workflow.lstm_training import load_final_model, set_random_seed
from workflow.standardize_lstm_data import (
    DEFAULT_DATA_DIR,
    DEFAULT_FOLDS_FILE,
    DEFAULT_SCALERS_DIR,
    FoldDataProcessor,
)


DEFAULT_RUNS_DIR = Path(
    "runs"
)
DEFAULT_OUTPUT_DIR = Path(
    "attributions"
)
SCOPES = ("local", "regional-seen", "regional-unseen")
EXPECTED_DYNAMIC_FEATURES = ["prcp", "tmean"]
PREDICTION_CHECK_ABS_TOL_MM_DAY = 1e-2
PREDICTION_CHECK_REL_TOL = 1e-4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=SCOPES, required=True)
    parser.add_argument(
        "--scenario", choices=sorted(TEMPORAL_EXPERIMENTS), required=True
    )
    parser.add_argument("--events-file", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=3, help="Regional model fold")
    parser.add_argument("--seen-fold", type=int, help="Required for regional-seen")
    parser.add_argument("--basins", nargs="*", help="Optional subset of event basins")
    parser.add_argument("--sequence-length", type=int, default=365)
    parser.add_argument("--explanation-length", type=int, default=180)
    parser.add_argument("--lead-days", type=int, default=0)
    parser.add_argument("--background-size", type=int, default=100)
    parser.add_argument("--gradient-samples", type=int, default=64)
    parser.add_argument("--gradient-batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--folds-file", type=Path, default=DEFAULT_FOLDS_FILE)
    parser.add_argument("--scalers-dir", type=Path, default=DEFAULT_SCALERS_DIR)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-basins", type=int)
    parser.add_argument("--max-events-per-basin", type=int)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _stable_seed(base_seed: int, *parts: object) -> int:
    text = "|".join([str(base_seed), *(str(part) for part in parts)])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _prediction_tolerance_mm_day(
    attribution_prediction: float, saved_prediction: float
) -> float:
    scale = max(abs(attribution_prediction), abs(saved_prediction))
    return max(PREDICTION_CHECK_ABS_TOL_MM_DAY, PREDICTION_CHECK_REL_TOL * scale)


def _atomic_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=path.parent)
    os.close(handle)
    temporary = Path(name)
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=path.parent)
    os.close(handle)
    temporary = Path(name)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=path.parent)
    os.close(handle)
    temporary = Path(name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_events(path: Path, scenario: str, basin_subset: Optional[Sequence[str]]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"basin_id": str})
    required = {"basin_id", "peak_date"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Event file is missing columns: {sorted(missing)}")
    frame["basin_id"] = frame["basin_id"].str.zfill(8)
    frame["peak_date"] = pd.to_datetime(frame["peak_date"], errors="raise")
    if "scenario" in frame.columns:
        frame = frame[frame["scenario"] == scenario]
    if basin_subset:
        requested = {str(value).zfill(8) for value in basin_subset}
        frame = frame[frame["basin_id"].isin(requested)]
        missing_basins = requested - set(frame["basin_id"])
        if missing_basins:
            raise ValueError(f"No events for requested basins: {sorted(missing_basins)}")
    frame = frame.sort_values(["basin_id", "peak_date"]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("No flood events remain after filtering")
    if frame.duplicated(["basin_id", "peak_date"]).any():
        raise ValueError("Event file contains duplicate basin/peak_date rows")
    return frame


def _background_dataset(
    processor: FoldDataProcessor,
    basin_ids: Sequence[str],
    scope: str,
    fold_id: Optional[int],
    sequence_length: int,
    lead_days: int,
) -> BasinWindowDataset:
    model_scope = "regional" if scope.startswith("regional") else "local"
    dataset = BasinWindowDataset(
        processor=processor,
        basin_ids=basin_ids,
        model_scope=model_scope,
        split_name="train",
        sequence_length=sequence_length,
        regional_fold=fold_id if model_scope == "regional" else None,
        lead_days=lead_days,
    )
    if dataset.dynamic_features != EXPECTED_DYNAMIC_FEATURES:
        raise ValueError(
            f"Expected features {EXPECTED_DYNAMIC_FEATURES}, found {dataset.dynamic_features}"
        )
    return dataset


def _sample_background(
    dataset: BasinWindowDataset,
    count: int,
    seed: int,
    explanation_length: int,
    train_start: str,
    train_end: str,
) -> Tuple[torch.Tensor, pd.DataFrame]:
    if count <= 0:
        raise ValueError("background-size must be positive")
    if not 1 <= explanation_length <= dataset.sequence_length:
        raise ValueError("explanation_length must fit inside the background window")
    start_day = np.datetime64(train_start, "D")
    end_day = np.datetime64(train_end, "D")
    eligible_parts: List[np.ndarray] = []
    basin_offset = 0
    for prepared in dataset.basins:
        # The background contributes only the explained rows. Check their dates
        # because retained rows can span more calendar days than their count.
        explanation_starts = prepared.input_end_indices - explanation_length + 1
        start_dates = prepared.dates[explanation_starts]
        end_dates = prepared.dates[prepared.input_end_indices]
        valid = (start_dates >= start_day) & (end_dates <= end_day)
        eligible_parts.append(np.flatnonzero(valid) + basin_offset)
        basin_offset += len(prepared.target_indices)
    eligible_indices = np.concatenate(eligible_parts)
    if len(eligible_indices) == 0:
        raise ValueError("No background windows lie fully inside the Train period")
    rng = np.random.default_rng(seed)
    indices = rng.choice(
        eligible_indices,
        size=count,
        replace=count > len(eligible_indices),
    )
    windows: List[torch.Tensor] = []
    rows: List[Dict[str, object]] = []
    for order, dataset_index in enumerate(indices):
        item = dataset[int(dataset_index)]
        basin_index = int(item["basin_index"].item())
        basin_offset = (
            0 if basin_index == 0 else dataset._cumulative_counts[basin_index - 1]
        )
        sample_index = int(dataset_index) - basin_offset
        prepared = dataset.basins[basin_index]
        input_start = int(prepared.input_start_indices[sample_index])
        input_end = int(prepared.input_end_indices[sample_index])
        explanation_start = input_end - explanation_length + 1
        windows.append(item["dynamic"].to(torch.float32))
        rows.append(
            {
                "background_order": order,
                "dataset_index": int(dataset_index),
                "source_basin_id": dataset.basin_ids[basin_index],
                "source_target_date": str(
                    np.datetime64(int(item["date_days"].item()), "D")
                ),
                "source_window_start_date": str(prepared.dates[input_start]),
                "source_window_end_date": str(prepared.dates[input_end]),
                "source_window_rows": input_end - input_start + 1,
                "source_explanation_start_date": str(
                    prepared.dates[explanation_start]
                ),
                "source_explanation_end_date": str(prepared.dates[input_end]),
                "source_explanation_rows": explanation_length,
                "split": "train",
            }
        )
    return torch.stack(windows), pd.DataFrame(rows)


def _expected_gradient_draws(n_backgrounds, n_samples, seed, sampling_method="iid"):
    """Draw the same uniform background/alpha target using IID or scrambled Sobol."""
    if n_backgrounds <= 0 or n_samples <= 0:
        raise ValueError("Background and sample counts must be positive")
    if sampling_method == "iid":
        # Preserve the historical random stream for all existing callers.
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        indices = torch.randint(0, n_backgrounds, (n_samples,), generator=generator)
        alphas = torch.rand((n_samples, 1, 1), generator=generator)
    elif sampling_method == "sobol":
        if n_samples & (n_samples - 1):
            raise ValueError("Sobol sample count must be a power of two")
        engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=int(seed))
        points = engine.draw_base2(int(n_samples).bit_length() - 1, dtype=torch.float64)
        indices = (points[:, 0] * n_backgrounds).floor().long().clamp_max(n_backgrounds - 1)
        alphas = points[:, 1].float().reshape(n_samples, 1, 1)
    else:
        raise ValueError(f"Unknown Expected Gradients sampling method: {sampling_method}")
    return indices, alphas


def expected_gradients(
    model: ShapForwardWrapper,
    dynamic: torch.Tensor,
    static: Optional[torch.Tensor],
    backgrounds: torch.Tensor,
    n_samples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    explanation_length: Optional[int] = None,
    sampling_method: str = "iid",
) -> Dict[str, np.ndarray | float]:
    """Expected Gradients with IID (legacy default) or scrambled Sobol integration."""
    if dynamic.shape[0] != 1 or dynamic.ndim != 3:
        raise ValueError("dynamic must have shape [1, sequence, features]")
    if backgrounds.ndim != 3 or backgrounds.shape[1:] != dynamic.shape[1:]:
        raise ValueError("Background windows do not match the explained input")
    if n_samples <= 0 or batch_size <= 0:
        raise ValueError("gradient-samples and gradient-batch-size must be positive")
    if explanation_length is None:
        explanation_length = dynamic.shape[1]
    if not 1 <= explanation_length <= dynamic.shape[1]:
        raise ValueError("explanation_length must fit inside the model input window")
    explanation_start = dynamic.shape[1] - explanation_length

    baseline_indices, alphas = _expected_gradient_draws(
        len(backgrounds), n_samples, seed, sampling_method
    )
    attribution_sum = torch.zeros(
        (1, explanation_length, dynamic.shape[2]),
        dtype=dynamic.dtype,
        device=device,
    )
    baseline_output_sum = 0.0
    dynamic_device = dynamic.to(device)
    static_device = static.to(device) if static is not None else None

    model.eval()
    with torch.no_grad():
        prediction = float(model(dynamic_device, static_device).reshape(-1)[0].item())

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        selected = backgrounds[baseline_indices[start:end]].to(device)
        alpha = alphas[start:end].to(device)
        explained = dynamic_device.expand(end - start, -1, -1)
        # Replace the explained rows while keeping the earlier rows and static
        # basin attributes fixed at the values for this flood.
        baseline = explained.clone()
        baseline[:, explanation_start:, :] = selected[:, explanation_start:, :]
        interpolated = (
            baseline + alpha * (explained - baseline)
        ).detach()
        interpolated.requires_grad_(True)
        static_batch = (
            static_device.expand(end - start, -1) if static_device is not None else None
        )
        outputs = model(interpolated, static_batch).reshape(-1)
        gradients = torch.autograd.grad(outputs.sum(), interpolated)[0]
        attribution_sum += (
            (explained[:, explanation_start:, :] - baseline[:, explanation_start:, :])
            * gradients[:, explanation_start:, :]
        ).sum(dim=0, keepdim=True)
        with torch.no_grad():
            baseline_outputs = model(baseline, static_batch).reshape(-1)
            baseline_output_sum += float(baseline_outputs.sum().item())

    attribution = attribution_sum / n_samples
    expected_baseline_output = baseline_output_sum / n_samples
    output_difference = prediction - expected_baseline_output
    attribution_sum_scalar = float(attribution.sum().item())
    residual = output_difference - attribution_sum_scalar
    return {
        "attribution": attribution.detach().cpu().numpy()[0].astype(np.float32),
        "prediction": prediction,
        "expected_baseline_output": expected_baseline_output,
        "output_difference": output_difference,
        "attribution_sum": attribution_sum_scalar,
        "completeness_residual": residual,
        "completeness_relative_error": abs(residual) / max(abs(output_difference), 1e-6),
        "sampled_background_indices": baseline_indices.numpy().astype(np.int64),
        "sampled_alphas": alphas.reshape(-1).numpy().astype(np.float32),
    }


def _target_prepared(
    processor: FoldDataProcessor,
    basin_id: str,
    scope: str,
    fold_id: int,
    sequence_length: int,
    lead_days: int,
) -> object:
    if scope == "local":
        return processor.shap(
            basin_id, "local", "test", sequence_length, lead_days=lead_days
        )
    return processor.shap(
        basin_id,
        "regional",
        "test",
        sequence_length,
        regional_fold=fold_id,
        lead_days=lead_days,
        regional_seen_test=scope == "regional-seen",
    )


def _checkpoint_path(args: argparse.Namespace, basin_id: str) -> Path:
    scenario_dir = args.runs_dir / args.scenario
    if args.scope == "local":
        return scenario_dir / "local" / basin_id / "final_model.pt"
    return scenario_dir / "regional" / f"fold_{args.fold:02d}" / "final_model.pt"


def _prediction_path(args: argparse.Namespace, basin_id: str) -> Path:
    scenario_dir = args.runs_dir / args.scenario
    if args.scope == "local":
        return scenario_dir / "local" / basin_id / "test_predictions.csv"
    regional_dir = scenario_dir / "regional" / f"fold_{args.fold:02d}"
    if args.scope == "regional-seen":
        return regional_dir / f"seen_test_fold_{args.seen_fold:02d}" / "test_predictions.csv"
    return regional_dir / "test_predictions.csv"


def _load_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"basin_id": str})
    frame["basin_id"] = frame["basin_id"].str.zfill(8)
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame.duplicated(["basin_id", "date"]).any():
        raise ValueError(f"Duplicate prediction rows: {path}")
    return frame.set_index(["basin_id", "date"])


def _validate_checkpoint(
    checkpoint: Dict[str, object], args: argparse.Namespace, basin_id: str
) -> None:
    metadata = checkpoint.get("run_metadata", {})
    if metadata.get("scenario_id") != args.scenario:
        raise ValueError("Checkpoint scenario does not match attribution scenario")
    if int(metadata.get("sequence_length", -1)) != args.sequence_length:
        raise ValueError("Checkpoint sequence length does not match attribution request")
    if int(metadata.get("lead_days", -1)) != args.lead_days:
        raise ValueError("Checkpoint lead_days does not match attribution request")
    if list(metadata.get("dynamic_features", [])) != EXPECTED_DYNAMIC_FEATURES:
        raise ValueError("Checkpoint dynamic feature order is not [prcp, tmean]")
    if args.scope == "local":
        if metadata.get("model_scope") != "local" or metadata.get("basin_id") != basin_id:
            raise ValueError(f"Local checkpoint metadata mismatch for {basin_id}")
    else:
        if metadata.get("model_scope") != "regional" or int(metadata.get("fold_id", -1)) != args.fold:
            raise ValueError("Regional checkpoint metadata mismatch")


def _inverse_dynamic(prepared: object, scaler: object, dynamic: np.ndarray) -> np.ndarray:
    basin_id = prepared.basin_id
    mean = np.asarray(scaler.dynamic_mean_by_basin[basin_id], dtype=np.float32)
    std = np.asarray(scaler.dynamic_std_by_basin[basin_id], dtype=np.float32)
    return dynamic * std + mean


def _basin_windows(
    prepared: object, events: pd.DataFrame, sequence_length: int
) -> List[Dict[str, object]]:
    sample_by_date = {
        prepared.dates[int(target_index)]: sample_index
        for sample_index, target_index in enumerate(prepared.target_indices)
    }
    windows: List[Dict[str, object]] = []
    for event in events.to_dict("records"):
        peak_day = np.datetime64(pd.Timestamp(event["peak_date"]).date(), "D")
        if peak_day not in sample_by_date:
            raise ValueError(
                f"No complete model input window for {prepared.basin_id} peak {peak_day}"
            )
        sample_index = sample_by_date[peak_day]
        start = int(prepared.input_start_indices[sample_index])
        end = int(prepared.input_end_indices[sample_index]) + 1
        dynamic = prepared.dynamic[start:end]
        input_dates = prepared.dates[start:end]
        if len(dynamic) != sequence_length or input_dates[-1] != peak_day:
            raise RuntimeError("Peak window is not aligned to the target date")
        windows.append(
            {
                "event": event,
                "dynamic": dynamic,
                "input_dates": input_dates,
                "static": prepared.static,
            }
        )
    return windows


def _lag_summary(attribution: np.ndarray, feature_names: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    sequence_length = attribution.shape[1]
    for feature_index, feature in enumerate(feature_names):
        for lag in range(1, sequence_length + 1):
            position = sequence_length - lag
            values = attribution[:, position, feature_index]
            rows.append(
                {
                    "feature": feature,
                    "lag": lag,
                    "n_events": len(values),
                    "mean_attribution_mm_day": float(np.mean(values)),
                    "median_attribution_mm_day": float(np.median(values)),
                    "mean_abs_attribution_mm_day": float(np.mean(np.abs(values))),
                    "median_abs_attribution_mm_day": float(np.median(np.abs(values))),
                    "q25_attribution_mm_day": float(np.quantile(values, 0.25)),
                    "q75_attribution_mm_day": float(np.quantile(values, 0.75)),
                }
            )
    return pd.DataFrame(rows)


def _regional_background(
    processor: FoldDataProcessor, args: argparse.Namespace
) -> Tuple[torch.Tensor, pd.DataFrame, List[str]]:
    scaler = processor.scaler(args.fold)
    training_basins = list(scaler.training_basins)
    dataset = _background_dataset(
        processor,
        training_basins,
        args.scope,
        args.fold,
        args.sequence_length,
        args.lead_days,
    )
    windows, manifest = _sample_background(
        dataset,
        args.background_size,
        _stable_seed(args.seed, args.scenario, args.fold, "regional-background"),
        args.explanation_length,
        processor.temporal_split.train.start,
        processor.temporal_split.train.end,
    )
    return windows, manifest, training_basins


def _validate_background_population(
    scope: str, target_basins: Iterable[str], population_basins: Iterable[str]
) -> None:
    targets = {str(value).zfill(8) for value in target_basins}
    population = {str(value).zfill(8) for value in population_basins}
    if not population:
        raise ValueError("Background population is empty")
    if scope == "local" and population != targets:
        raise RuntimeError("Local background must contain only its target basin")
    if scope == "regional-unseen":
        overlap = targets & population
        if overlap:
            raise RuntimeError(f"Held-out basins entered Regional background: {sorted(overlap)}")


def _output_root(
    args: argparse.Namespace, processor: FoldDataProcessor, basin_ids: Sequence[str]
) -> Path:
    label = args.scope
    if args.scope == "local":
        target_folds = sorted({int(processor.fold_by_basin[basin]) for basin in basin_ids})
        fold_label = "_".join(f"{fold:02d}" for fold in target_folds)
        label += f"_fold_{fold_label}"
    if args.scope.startswith("regional"):
        label += f"_fold_{args.fold:02d}"
    if args.scope == "regional-seen":
        label += f"_seen_fold_{args.seen_fold:02d}"
    if args.max_basins is not None or args.max_events_per_basin is not None:
        label += (
            f"_smoke_b{args.max_basins or 'all'}"
            f"_e{args.max_events_per_basin or 'all'}"
        )
    return (
        args.output_dir
        / f"q95_sep15_gradientshap_lag{args.explanation_length}"
        / args.scenario
        / label
    )


def _validate_args(args: argparse.Namespace) -> None:
    if not 1 <= args.fold <= 10:
        raise ValueError("--fold must be in 1..10")
    if args.scope == "regional-seen":
        if args.seen_fold is None or not 1 <= args.seen_fold <= 10:
            raise ValueError("regional-seen requires --seen-fold in 1..10")
        if args.seen_fold == args.fold:
            raise ValueError("--seen-fold must differ from the Regional held-out fold")
    elif args.seen_fold is not None:
        raise ValueError("--seen-fold is only valid for regional-seen")
    if args.sequence_length != 365:
        raise ValueError("This experiment must retain the trained 365-row sequence length")
    if args.explanation_length != 180:
        raise ValueError("This experiment uses a fixed 180-row attribution window")
    if args.background_size <= 0 or args.gradient_samples <= 0:
        raise ValueError("Background and gradient sample counts must be positive")


def main() -> int:
    args = parse_args()
    _validate_args(args)
    set_random_seed(args.seed)
    device = torch.device(args.device)
    processor = FoldDataProcessor(
        data_dir=args.data_dir,
        folds_file=args.folds_file,
        scalers_dir=args.scalers_dir,
        temporal_split=get_temporal_split(args.scenario),
    )
    events = _load_events(args.events_file, args.scenario, args.basins)
    basin_ids = sorted(events["basin_id"].unique())
    if args.max_basins is not None:
        basin_ids = basin_ids[: args.max_basins]
        events = events[events["basin_id"].isin(basin_ids)].copy()

    output_root = _output_root(args, processor, basin_ids)
    basin_dir = output_root / "basins"
    background_dir = output_root / "backgrounds"
    output_root.mkdir(parents=True, exist_ok=True)

    regional_background = None
    regional_model = None
    regional_checkpoint = None
    background_population_basins: List[str] = []
    background_manifest_rows: List[pd.DataFrame] = []
    regional_predictions = None
    if args.scope.startswith("regional"):
        scaler = processor.scaler(args.fold)
        allowed = set(
            scaler.unseen_basins if args.scope == "regional-unseen" else scaler.training_basins
        )
        invalid = set(basin_ids) - allowed
        if invalid:
            raise ValueError(f"Target basins are outside the requested Regional scope: {sorted(invalid)}")
        if args.scope == "regional-seen":
            wrong_fold = [
                basin
                for basin in basin_ids
                if int(processor.fold_by_basin[basin]) != args.seen_fold
            ]
            if wrong_fold:
                raise ValueError(f"Target basins are not in seen fold {args.seen_fold}: {wrong_fold}")
        regional_background, manifest, background_population_basins = _regional_background(
            processor, args
        )
        _validate_background_population(
            args.scope, basin_ids, background_population_basins
        )
        manifest.insert(0, "target_scope", args.scope)
        background_manifest_rows.append(manifest)
        regional_checkpoint_path = _checkpoint_path(args, basin_ids[0])
        regional_model, regional_checkpoint = load_final_model(
            regional_checkpoint_path, device
        )
        _validate_checkpoint(regional_checkpoint, args, basin_ids[0])
        regional_predictions = _load_predictions(_prediction_path(args, basin_ids[0]))

    all_event_frames: List[pd.DataFrame] = []
    all_npz_paths: List[Path] = []
    with tqdm(basin_ids, desc=f"{args.scope} basins", unit="basin", dynamic_ncols=True) as progress:
        for basin_id in progress:
            progress.set_postfix_str(basin_id)
            basin_npz = basin_dir / f"{basin_id}.npz"
            basin_events_path = basin_dir / f"{basin_id}_events.csv"
            basin_background_path = background_dir / f"{basin_id}_background.csv"
            if args.resume and basin_npz.is_file() and basin_events_path.is_file():
                all_npz_paths.append(basin_npz)
                all_event_frames.append(pd.read_csv(basin_events_path, dtype={"basin_id": str}))
                if args.scope == "local":
                    if not basin_background_path.is_file():
                        raise FileNotFoundError(
                            f"Resume output lacks Local background manifest: {basin_background_path}"
                        )
                    background_manifest_rows.append(
                        pd.read_csv(basin_background_path, dtype={"source_basin_id": str})
                    )
                continue

            basin_events = events[events["basin_id"] == basin_id].copy()
            if args.max_events_per_basin is not None:
                basin_events = basin_events.iloc[: args.max_events_per_basin].copy()
            prepared = _target_prepared(
                processor,
                basin_id,
                args.scope,
                args.fold,
                args.sequence_length,
                args.lead_days,
            )
            windows = _basin_windows(prepared, basin_events, args.sequence_length)

            if args.scope == "local":
                background_dataset = _background_dataset(
                    processor,
                    [basin_id],
                    "local",
                    None,
                    args.sequence_length,
                    args.lead_days,
                )
                background, manifest = _sample_background(
                    background_dataset,
                    args.background_size,
                    _stable_seed(args.seed, args.scenario, basin_id, "local-background"),
                    args.explanation_length,
                    processor.temporal_split.train.start,
                    processor.temporal_split.train.end,
                )
                _validate_background_population(
                    "local", [basin_id], manifest["source_basin_id"]
                )
                manifest.insert(0, "target_scope", args.scope)
                manifest.insert(1, "target_basin_id", basin_id)
                background_manifest_rows.append(manifest)
                _atomic_csv(basin_background_path, manifest)
                checkpoint_path = _checkpoint_path(args, basin_id)
                model, checkpoint = load_final_model(checkpoint_path, device)
                _validate_checkpoint(checkpoint, args, basin_id)
                predictions = _load_predictions(_prediction_path(args, basin_id))
            else:
                background = regional_background
                checkpoint_path = _checkpoint_path(args, basin_id)
                model, checkpoint = regional_model, regional_checkpoint
                predictions = regional_predictions

            shap_model = ShapForwardWrapper(model)
            fold_id = args.fold if args.scope.startswith("regional") else int(
                processor.fold_by_basin[basin_id]
            )
            scaler = processor.scaler(fold_id)
            attribution_model: List[np.ndarray] = []
            attribution_raw: List[np.ndarray] = []
            input_standardized: List[np.ndarray] = []
            input_raw: List[np.ndarray] = []
            input_date_days: List[np.ndarray] = []
            sampled_background_indices: List[np.ndarray] = []
            event_rows: List[Dict[str, object]] = []

            for event_number, window in enumerate(
                tqdm(windows, desc=f"{basin_id} peaks", unit="peak", leave=False, dynamic_ncols=True)
            ):
                event = window["event"]
                peak_date = pd.Timestamp(event["peak_date"])
                dynamic_np = np.asarray(window["dynamic"], dtype=np.float32)
                dynamic = torch.from_numpy(dynamic_np).unsqueeze(0)
                static_np = window["static"]
                static = (
                    torch.from_numpy(np.asarray(static_np, dtype=np.float32)).unsqueeze(0)
                    if static_np is not None
                    else None
                )
                event_seed = _stable_seed(
                    args.seed, args.scope, args.scenario, basin_id, peak_date.date()
                )
                key = (basin_id, peak_date)
                if key not in predictions.index:
                    raise ValueError(f"Saved prediction missing for {basin_id}/{peak_date.date()}")
                saved_prediction = float(predictions.loc[key, "Q_simulated_mm_day"])
                dynamic_device = dynamic.to(device)
                static_device = static.to(device) if static is not None else None
                model.eval()
                with torch.no_grad():
                    reference_prediction_model_scale = float(
                        model(dynamic_device, static_device).reshape(-1)[0].item()
                    )
                reference_prediction_mm_day = float(
                    scaler.inverse_target(
                        np.asarray([reference_prediction_model_scale])
                    )[0]
                )
                prediction_abs_error = abs(
                    reference_prediction_mm_day - saved_prediction
                )
                prediction_tolerance = _prediction_tolerance_mm_day(
                    reference_prediction_mm_day, saved_prediction
                )
                if prediction_abs_error > prediction_tolerance:
                    raise RuntimeError(
                        f"Checkpoint forward differs from saved prediction for {basin_id}/"
                        f"{peak_date.date()}: error={prediction_abs_error:.3e}, "
                        f"tolerance={prediction_tolerance:.3e} mm/day"
                    )
                result = expected_gradients(
                    shap_model,
                    dynamic,
                    static,
                    background,
                    args.gradient_samples,
                    args.gradient_batch_size,
                    event_seed,
                    device,
                    args.explanation_length,
                )
                attribution = np.asarray(result["attribution"], dtype=np.float32)
                attribution_mm_day = attribution * float(scaler.target_std)
                attribution_prediction_mm_day = float(
                    scaler.inverse_target(np.asarray([result["prediction"]]))[0]
                )
                attribution_backend_abs_difference = abs(
                    attribution_prediction_mm_day - reference_prediction_mm_day
                )
                dates = np.asarray(window["input_dates"], dtype="datetime64[D]")
                raw_dynamic = _inverse_dynamic(prepared, scaler, dynamic_np)
                explanation_slice = slice(-args.explanation_length, None)
                explanation_dates = dates[explanation_slice]
                attribution_model.append(attribution)
                attribution_raw.append(attribution_mm_day.astype(np.float32))
                input_standardized.append(dynamic_np[explanation_slice])
                input_raw.append(raw_dynamic[explanation_slice].astype(np.float32))
                input_date_days.append(explanation_dates.astype(np.int64))
                sampled_background_indices.append(
                    np.asarray(result["sampled_background_indices"], dtype=np.int64)
                )
                event_rows.append(
                    {
                        "event_index_within_basin": event_number,
                        "scenario": args.scenario,
                        "scope": args.scope,
                        "regional_fold": args.fold if args.scope.startswith("regional") else "",
                        "seen_fold": args.seen_fold if args.scope == "regional-seen" else "",
                        "basin_id": basin_id,
                        "peak_date": peak_date.date().isoformat(),
                        "model_window_start_date": str(dates[0]),
                        "model_window_end_date": str(dates[-1]),
                        "model_window_rows": len(dates),
                        "explanation_window_start_date": str(explanation_dates[0]),
                        "explanation_window_end_date": str(explanation_dates[-1]),
                        "explanation_window_rows": len(explanation_dates),
                        "observed_peak_mm_day": event.get("peak_q", np.nan),
                        "prediction_mm_day": reference_prediction_mm_day,
                        "saved_prediction_mm_day": saved_prediction,
                        "prediction_check_abs_error_mm_day": prediction_abs_error,
                        "prediction_check_tolerance_mm_day": prediction_tolerance,
                        "attribution_backend_prediction_mm_day": (
                            attribution_prediction_mm_day
                        ),
                        "attribution_backend_abs_difference_mm_day": (
                            attribution_backend_abs_difference
                        ),
                        "expected_conditional_background_output_model_scale": result[
                            "expected_baseline_output"
                        ],
                        "prediction_model_scale": result["prediction"],
                        "checkpoint_forward_prediction_model_scale": (
                            reference_prediction_model_scale
                        ),
                        "output_difference_model_scale": result["output_difference"],
                        "attribution_sum_model_scale": result["attribution_sum"],
                        "completeness_residual_model_scale": result[
                            "completeness_residual"
                        ],
                        "completeness_relative_error": result[
                            "completeness_relative_error"
                        ],
                        "gradient_samples": args.gradient_samples,
                        "background_size": args.background_size,
                        "event_seed": event_seed,
                        "checkpoint": str(checkpoint_path.resolve()),
                        "target_std_mm_day": float(scaler.target_std),
                    }
                )

            arrays = {
                "attribution_model_scale": np.stack(attribution_model),
                "attribution_mm_day": np.stack(attribution_raw),
                "input_standardized": np.stack(input_standardized),
                "input_raw": np.stack(input_raw),
                "input_date_days": np.stack(input_date_days),
                "sampled_background_indices": np.stack(sampled_background_indices),
                "feature_names": np.asarray(EXPECTED_DYNAMIC_FEATURES),
            }
            _atomic_npz(basin_npz, **arrays)
            basin_event_frame = pd.DataFrame(event_rows)
            _atomic_csv(basin_events_path, basin_event_frame)
            all_npz_paths.append(basin_npz)
            all_event_frames.append(basin_event_frame)
            if args.scope == "local":
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    if not all_npz_paths:
        raise RuntimeError("No attribution outputs were produced")
    combined: Dict[str, List[np.ndarray]] = {
        "attribution_model_scale": [],
        "attribution_mm_day": [],
        "input_standardized": [],
        "input_raw": [],
        "input_date_days": [],
        "sampled_background_indices": [],
    }
    for path in all_npz_paths:
        with np.load(path) as payload:
            for name in combined:
                combined[name].append(payload[name])
    combined_arrays = {name: np.concatenate(values, axis=0) for name, values in combined.items()}
    combined_arrays["feature_names"] = np.asarray(EXPECTED_DYNAMIC_FEATURES)
    _atomic_npz(output_root / "attributions.npz", **combined_arrays)
    event_index = pd.concat(all_event_frames, ignore_index=True)
    event_index.insert(0, "global_event_index", np.arange(len(event_index)))
    _atomic_csv(output_root / "event_index.csv", event_index)
    background_manifest = pd.concat(background_manifest_rows, ignore_index=True)
    _atomic_csv(background_dir / "background_manifest.csv", background_manifest)
    lag_summary = _lag_summary(
        combined_arrays["attribution_mm_day"], EXPECTED_DYNAMIC_FEATURES
    )
    _atomic_csv(output_root / "lag_profile_summary.csv", lag_summary)

    checkpoint_references = []
    for raw_path in sorted(event_index["checkpoint"].unique()):
        checkpoint_path = Path(raw_path)
        checkpoint_references.append(
            {"path": str(checkpoint_path), "sha256": _sha256(checkpoint_path)}
        )
    scaler_folds = (
        [args.fold]
        if args.scope.startswith("regional")
        else sorted({int(processor.fold_by_basin[basin]) for basin in basin_ids})
    )
    scaler_references = []
    for fold_id in scaler_folds:
        scaler_path = processor.scaler_path(fold_id).resolve()
        scaler_references.append(
            {
                "fold_id": fold_id,
                "path": str(scaler_path),
                "sha256": _sha256(scaler_path),
            }
        )

    metadata = {
        "method": (
            "Conditional Expected Gradients / GradientSHAP over the final "
            "180 model rows, without Gaussian noise"
        ),
        "scope": args.scope,
        "scenario": args.scenario,
        "regional_fold": args.fold if args.scope.startswith("regional") else None,
        "seen_fold": args.seen_fold,
        "events_file": str(args.events_file.resolve()),
        "events_file_sha256": _sha256(args.events_file),
        "event_rule": "observed Q95 peaks separated by >=15 calendar days",
        "explained_date": "observed peak_date",
        "sequence_length": args.sequence_length,
        "explanation_length": args.explanation_length,
        "lag_definition": "lag=1 is peak_date; lag=180 is the oldest explained model row",
        "conditional_baseline": (
            "first 185 model rows fixed to the event input; only final 180 rows "
            "are replaced by/interpolated from Train-background windows"
        ),
        "missing_date_note": "lags are model-row lags; calendar gaps are retained in input_date_days",
        "dynamic_features": EXPECTED_DYNAMIC_FEATURES,
        "static_attribution": False,
        "regional_static_handling": "target basin static vector held fixed along every path",
        "background_size": args.background_size,
        "gradient_samples_per_event": args.gradient_samples,
        "gradient_batch_size": args.gradient_batch_size,
        "gaussian_noise_stdev": 0.0,
        "seed": args.seed,
        "background_rule": (
            "same basin; explained background rows fully inside Train"
            if args.scope == "local"
            else (
                "Regional fold training basins only; explained background rows "
                "fully inside Train"
            )
        ),
        "background_train_period": {
            "start": processor.temporal_split.train.start,
            "end": processor.temporal_split.train.end,
        },
        "background_population_basins": background_population_basins,
        "target_basins": basin_ids,
        "checkpoint_references": checkpoint_references,
        "scaler_references": scaler_references,
        "held_out_background_overlap": (
            sorted(set(basin_ids) & set(background_population_basins))
            if args.scope == "regional-unseen"
            else None
        ),
        "n_events": len(event_index),
        "output_units": {
            "attribution_model_scale": "standardized discharge",
            "attribution_mm_day": "mm/day",
            "input_raw": {"prcp": "source units", "tmean": "source units"},
        },
        "prediction_check_max_abs_error_mm_day": float(
            event_index["prediction_check_abs_error_mm_day"].max()
        ),
        "attribution_backend_max_abs_difference_mm_day": float(
            event_index["attribution_backend_abs_difference_mm_day"].max()
        ),
        "prediction_check_tolerance": {
            "absolute_mm_day": PREDICTION_CHECK_ABS_TOL_MM_DAY,
            "relative": PREDICTION_CHECK_REL_TOL,
            "rule": "max(absolute_mm_day, relative * max(abs(current), abs(saved)))",
            "checked_forward": "standard cuDNN checkpoint forward versus saved prediction",
        },
        "attribution_backend_note": (
            "Gradient forward disables cuDNN for LSTM backward; its numerical "
            "difference from the standard checkpoint forward is recorded, not used "
            "as a checkpoint-integrity failure"
        ),
        "completeness_relative_error": {
            "median": float(event_index["completeness_relative_error"].median()),
            "p95": float(event_index["completeness_relative_error"].quantile(0.95)),
            "max": float(event_index["completeness_relative_error"].max()),
        },
    }
    _atomic_json(output_root / "run_metadata.json", metadata)
    print(f"Attribution outputs: {output_root}")
    print(f"Events: {len(event_index)} | basins: {len(basin_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
