#!/usr/bin/env python3
"""Compute paired expected-gradients attributions from saved LSTM checkpoints."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from workflow.attribute_flood_peaks import (
    EXPECTED_DYNAMIC_FEATURES, _atomic_npz, _background_dataset, _basin_windows,
    _inverse_dynamic, _prediction_tolerance_mm_day, _sample_background,
    _stable_seed, _target_prepared, _validate_checkpoint, expected_gradients,
)
from workflow.experiment_splits import get_temporal_split
from workflow.lstm_baseline import ShapForwardWrapper
from workflow.lstm_training import KRATZERT_2019_STRATEGY_ID, load_final_model
from workflow.paired_attribution_core import (
    PROTOCOL_VERSION, SCENARIOS, atomic_csv, atomic_json, attribution_metrics,
    basin_id, fingerprint, load_catalog, paired_metrics, read_cached_event,
    regional_seen_fold, sha256,
)
from workflow.paired_scaler_compatibility import verify_eligibility_compatibility
from workflow.standardize_lstm_data import FoldDataProcessor


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "outputs/state_probing/paired_attribution"
SOURCE_FILES = ("workflow/run_paired_attribution.py", "workflow/paired_attribution_core.py",
                "workflow/paired_scaler_compatibility.py",
                "analysis/stage08_state_probing/compatibility/late_to_early_eligibility_after_fix.csv",
                "analysis/stage08_state_probing/compatibility/late_to_early_fold03_after_fix.json",
                "workflow/attribute_flood_peaks.py", "workflow/experiment_splits.py", "workflow/lstm_baseline.py",
                "workflow/lstm_dataset.py", "workflow/lstm_training.py", "workflow/standardize_lstm_data.py")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("audit", "smoke", "qa", "run"))
    p.add_argument("--project-dir", type=Path, default=ROOT)
    p.add_argument("--events-file", type=Path, default=ROOT / "data/flood_events.csv")
    p.add_argument("--basin-list", type=Path, default=ROOT / "data/config/analysis_basins_370.csv")
    p.add_argument("--output-dir", type=Path, default=STAGE / "outputs_common_background")
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--background-size", type=int, default=100)
    p.add_argument("--gradient-samples", type=int, default=256)
    p.add_argument("--gradient-sampling", choices=("iid", "sobol"), default="iid")
    p.add_argument("--gradient-batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261016)
    p.add_argument("--qa-basins", type=int, default=5)
    p.add_argument("--qa-windows", type=int, default=10)
    p.add_argument("--smoke-basins", type=int, default=2)
    p.add_argument("--smoke-events", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--expected-basins", type=int, default=370)
    p.add_argument("--expected-events", type=int, default=46440)
    args = p.parse_args(argv)
    for key in ("background_size", "gradient_samples", "gradient_batch_size", "qa_basins",
                "qa_windows", "smoke_basins", "smoke_events"):
        if getattr(args, key) <= 0:
            p.error(f"--{key.replace('_', '-')} must be positive")
    if len(set(args.scenarios)) != len(args.scenarios):
        p.error("Duplicate scenarios")
    if args.gradient_sampling == "sobol" and args.gradient_samples & (args.gradient_samples - 1):
        p.error("--gradient-samples must be a power of two for Sobol integration")
    # The same root paths work after copying the project to another computer.
    args.data_dir = args.project_dir / "sourceData"
    args.folds_file = args.project_dir / "folds.csv"
    args.scalers_dir = args.project_dir / "scalers"
    args.runs_dir = args.project_dir / "runs"
    return args


def checkpoint_paths(args, scenario, basin, target_fold):
    base = args.runs_dir / scenario
    return {"regional": base / "regional" / f"fold_{regional_seen_fold(target_fold):02d}" / "final_model.pt",
            "local": base / "local" / basin / "final_model.pt"}


def validate_checkpoint(checkpoint, scenario, basin, target_fold, role, scaler):
    fold = regional_seen_fold(target_fold) if role == "regional" else target_fold
    request = SimpleNamespace(scenario=scenario, sequence_length=365, lead_days=0,
                              scope="regional-seen" if role == "regional" else "local", fold=fold)
    _validate_checkpoint(checkpoint, request, basin)
    metadata = checkpoint.get("run_metadata", {})
    if checkpoint.get("epoch") != 30 or metadata.get("training_strategy_id") != KRATZERT_2019_STRATEGY_ID:
        raise ValueError("Not the approved fixed30 final checkpoint")
    if metadata.get("test_used_for_selection") is not False:
        raise ValueError("The checkpoint must record that model selection excluded test data.")
    config = checkpoint["model_config"]
    expected_static = 27 if role == "regional" else 0
    if config["dynamic_input_size"] != 2 or config["static_input_size"] != expected_static:
        raise ValueError("Expected P/T and Regional27/Local0 static inputs")
    if config["num_layers"] != 1 or config["output_size"] != 1:
        raise ValueError("Not the approved standard one-layer scalar-output LSTM")
    if role == "regional" and basin not in metadata.get("training_basins", []):
        raise ValueError("Target basin is absent from checkpoint training_basins")
    if role == "local" and metadata.get("training_basins") != [basin]:
        raise ValueError("Local checkpoint has a different training basin population")
    split = get_temporal_split(scenario)
    if metadata.get("temporal_split") != split.as_dict():
        raise ValueError("Checkpoint temporal split differs from the frozen experiment")
    saved_scaler = metadata.get("scaler_path", checkpoint.get("scaler_reference", ""))
    if Path(str(saved_scaler).replace("\\", "/")).name != f"scaler_fold_{fold:02d}.json":
        raise ValueError("Checkpoint scaler reference does not match expected fold")
    return verify_eligibility_compatibility(metadata, scaler, role, basin)


def build_manifest(args):
    events = load_catalog(args.events_file, args.basin_list, args.scenarios,
                          args.expected_basins, args.expected_events)
    folds = pd.read_csv(args.folds_file, dtype={"basin_id": str})
    folds["basin_id"] = folds.basin_id.map(basin_id)
    if folds.basin_id.duplicated().any():
        raise ValueError("Duplicate basin IDs in folds.csv")
    mapping = dict(zip(folds.basin_id, folds.fold.astype(int)))
    if set(events.basin_id) - set(mapping):
        raise ValueError("Selected basin missing from folds.csv")
    events["target_fold"] = events.basin_id.map(mapping).astype(int)
    events["regional_fold"] = events.target_fold.map(regional_seen_fold)
    for scenario in args.scenarios:
        period = get_temporal_split(scenario).test
        dates = events.loc[events.scenario == scenario, "peak_date"]
        if not dates.between(period.start, period.end).all():
            raise ValueError("Event target date outside its scenario Test")
    return events.sort_values(["scenario", "regional_fold", "basin_id", "peak_date"]).reset_index(drop=True)


def audit(args, events):
    """Content fingerprint + actual CPU checkpoint load. No Q-model training."""
    references = {"data": {}, "models": {}, "scalers": {}, "eligibility": {}}
    rows = []
    configs = {}
    processors = {}
    for scenario in args.scenarios:
        processors[scenario] = FoldDataProcessor(args.data_dir, args.folds_file,
                                               args.scalers_dir, get_temporal_split(scenario))
    jobs = list(events.groupby(["scenario", "basin_id"], sort=True))
    for (scenario, basin), frame in tqdm(jobs, desc="Audit paired basins", unit="basin", dynamic_ncols=True):
        fold = int(frame.target_fold.iloc[0])
        processor = processors[scenario]
        role, path, compatibility_checks = "", None, {}
        try:
            data = processor.basin_files[basin]
            if basin not in references["data"]:
                references["data"][basin] = sha256(data)
            for role, path in checkpoint_paths(args, scenario, basin, fold).items():
                scaler_fold = regional_seen_fold(fold) if role == "regional" else fold
                scaler = processor.scaler(scaler_fold)
                key = f"{scenario}/{role}/" + (f"fold_{scaler_fold:02d}" if role == "regional" else basin)
                scaler_key = f"{scenario}/fold_{scaler_fold:02d}"
                if scaler_key not in references["scalers"]:
                    spath = processor.scaler_path(scaler_fold)
                    references["scalers"][scaler_key] = sha256(spath)
                    references["eligibility"][scaler_key] = sha256(spath.parent / scaler.eligibility_file)
                if key not in references["models"]:
                    model, checkpoint = load_final_model(path, torch.device("cpu"))
                    compatibility = validate_checkpoint(checkpoint, scenario, basin, fold, role, scaler)
                    references["models"][key] = sha256(path)
                    configs[key] = {"config": checkpoint["model_config"],
                                    "eligibility_check": compatibility,
                                    "seed": checkpoint.get("random_seed", checkpoint["run_metadata"].get("training_config", {}).get("seed")),
                                    "training_basins": checkpoint["run_metadata"]["training_basins"]}
                    del model, checkpoint
                elif role == "regional" and basin not in configs[key]["training_basins"]:
                    raise ValueError("Target absent from cached Regional training population")
                config = configs[key]["config"]
                compatibility_checks[role] = configs[key]["eligibility_check"]["status"]
                if role == "regional":
                    rconfig = config
                else:
                    for name in ("hidden_size", "dropout", "num_layers", "output_size"):
                        if config[name] != rconfig[name]:
                            raise ValueError(f"Regional/Local capacity mismatch: {name}")
                if scaler.dynamic_features != EXPECTED_DYNAMIC_FEATURES or scaler.sequence_length != 365:
                    raise ValueError("Scaler feature order/window differs")
            rows.append({"scenario": scenario, "basin_id": basin, "status": "ok", "detail": "",
                         "regional_eligibility_check": compatibility_checks.get("regional", ""),
                         "local_eligibility_check": compatibility_checks.get("local", ""),
                         "target_fold": fold, "regional_fold": regional_seen_fold(fold), "n_events": len(frame)})
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
            rows.append({"scenario": scenario, "basin_id": basin, "status": "error", "detail": str(exc),
                         "failed_role": role, "failed_checkpoint": str(path) if path else "",
                         "target_fold": fold, "regional_fold": regional_seen_fold(fold), "n_events": len(frame)})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = pd.DataFrame(rows)
    atomic_csv(args.output_dir / "model_audit.csv", report)
    compatibility_rows = [{"model": key, **value["eligibility_check"]} for key, value in configs.items()]
    atomic_csv(args.output_dir / "eligibility_compatibility_audit.csv", pd.DataFrame(compatibility_rows))
    compatible = [r for r in compatibility_rows if r["status"] != "exact_match"]
    if compatible:
        tqdm.write(f"Fold 3 compatibility checks passed for {len(compatible)} unique checkpoints; "
                   "fold03 eligibility-only correction, archived scaler fields match exactly")
    if (report.status != "ok").any():
        failures = report.loc[report.status != "ok", "detail"].value_counts().head(8)
        for reason, count in failures.items():
            tqdm.write(f"[AUDIT FAILURE] {count} basin/direction pairs | {reason}")
        raise ValueError(f"Model audit failed; inspect {args.output_dir / 'model_audit.csv'}")
    source_hashes = {name: sha256(ROOT / name) for name in SOURCE_FILES}
    protocol = {"version": PROTOCOL_VERSION, "events_sha256": sha256(args.events_file),
                "basins_sha256": sha256(args.basin_list), "folds_sha256": sha256(args.folds_file),
                "scenarios": args.scenarios, "seed": args.seed, "background_size": args.background_size,
                "gradient_samples": args.gradient_samples, "gradient_batch_size": args.gradient_batch_size,
                "gradient_sampling": args.gradient_sampling,
                "qa_basins": args.qa_basins, "qa_windows": args.qa_windows,
                "device": args.device, "torch": torch.__version__, "numpy": np.__version__,
                "pandas": pd.__version__, "python": platform.python_version(),
                "sources": source_hashes, "inputs": references,
                "checkpoint_metadata": {key: {"model_config": value["config"], "seed": value["seed"],
                    "eligibility_check": value["eligibility_check"],
                    "n_training_basins": len(value["training_basins"])} for key, value in configs.items()},
                "near_zero_rule": "sum(abs(phi_mm_day)) <= 1e-6 * max(two target_std)",
                "metrics": ["P_share", "L90_steps"], "sequence_rows": 365, "explained_rows": 180,
                "excluded_from_claim": "physical truth, complete lag shapes, unseen classification"}
    stamp = fingerprint(protocol)
    config_path = args.output_dir / "run_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous["config_hash"] != stamp:
            raise ValueError("Existing output config/input fingerprint differs; choose a NEW output directory")
    atomic_json(config_path, {"config_hash": stamp, "protocol": protocol})
    atomic_csv(args.output_dir / "pairing_manifest.csv", events)
    return stamp, processors


def standardize_raw(raw, scaler, basin):
    mean = np.asarray(scaler.dynamic_mean_by_basin[basin], dtype=np.float32)
    std = np.asarray(scaler.dynamic_std_by_basin[basin], dtype=np.float32)
    return np.asarray((raw - mean) / std, dtype=np.float32)


def setup_pair(args, processor, scenario, basin, fold, device):
    paths = checkpoint_paths(args, scenario, basin, fold)
    models, scalers, prepared = {}, {}, {}
    for role in ("regional", "local"):
        model, checkpoint = load_final_model(paths[role], device)
        scaler_fold = regional_seen_fold(fold) if role == "regional" else fold
        scalers[role] = processor.scaler(scaler_fold)
        validate_checkpoint(checkpoint, scenario, basin, fold, role, scalers[role])
        models[role] = model
        prepared[role] = _target_prepared(processor, basin,
            "regional-seen" if role == "regional" else "local", regional_seen_fold(fold), 365, 0)
    dataset = _background_dataset(processor, [basin], "local", None, 365, 0)
    windows, manifest = _sample_background(dataset, args.background_size,
        _stable_seed(args.seed, scenario, basin, "COMMON_BACKGROUND"), 180,
        processor.temporal_split.train.start, processor.temporal_split.train.end)
    raw = _inverse_dynamic(dataset.basins[0], scalers["local"], windows.numpy())
    backgrounds = {role: torch.from_numpy(standardize_raw(raw, scalers[role], basin)) for role in models}
    bdir = args.output_dir / "backgrounds" / scenario
    manifest["target_basin_id"] = basin
    manifest["background_raw_sha256"] = fingerprint(raw.tolist())
    atomic_csv(bdir / f"{basin}.csv", manifest)
    return SimpleNamespace(models=models, wrappers={r: ShapForwardWrapper(m) for r, m in models.items()},
                           scalers=scalers, prepared=prepared, backgrounds=backgrounds,
                           background_raw=raw, manifest=manifest, basin=basin)


def get_window(prepared, event):
    return _basin_windows(prepared, pd.DataFrame([event]), 365)[0]


def paired_windows(pair, event):
    windows = {role: get_window(pair.prepared[role], event) for role in pair.models}
    r, l = windows["regional"], windows["local"]
    if not np.array_equal(r["input_dates"], l["input_dates"]):
        raise ValueError("Regional/Local input date rows differ")
    raw = {role: _inverse_dynamic(pair.prepared[role], pair.scalers[role], window["dynamic"])
           for role, window in windows.items()}
    if not np.allclose(raw["regional"], raw["local"], rtol=2e-5, atol=2e-4):
        raise ValueError("Regional/Local physical input windows differ")
    return windows


def evaluate_pair(args, pair, windows, seed, samples, device):
    results, phi = {}, {}
    for role in ("regional", "local"):
        window = windows[role]
        dynamic = torch.from_numpy(np.asarray(window["dynamic"], dtype=np.float32)).unsqueeze(0)
        static = None if window["static"] is None else torch.from_numpy(
            np.asarray(window["static"], dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            standard = float(pair.models[role](dynamic.to(device), None if static is None else static.to(device)).item())
        result = expected_gradients(pair.wrappers[role], dynamic, static, pair.backgrounds[role],
                                    samples, args.gradient_batch_size, seed, device, 180,
                                    sampling_method=args.gradient_sampling)
        scaler = pair.scalers[role]
        result["standard_prediction_mm_day"] = float(scaler.inverse_target(np.array([standard]))[0])
        result["eg_prediction_mm_day"] = float(scaler.inverse_target(np.array([result["prediction"]]))[0])
        result["backend_drift_mm_day"] = abs(result["eg_prediction_mm_day"] - result["standard_prediction_mm_day"])
        if result["backend_drift_mm_day"] > _prediction_tolerance_mm_day(
                result["eg_prediction_mm_day"], result["standard_prediction_mm_day"]):
            raise ValueError(f"{role} attribution backend does not reproduce the standard forward: "
                             f"{result['backend_drift_mm_day']:.6g} mm/day")
        phi[role] = np.asarray(result["attribution"], dtype=np.float32) * float(scaler.target_std)
        results[role] = result
    if not np.array_equal(results["regional"]["sampled_background_indices"],
                          results["local"]["sampled_background_indices"]):
        raise RuntimeError("Common Monte Carlo draws diverged")
    if not np.array_equal(results["regional"]["sampled_alphas"], results["local"]["sampled_alphas"]):
        raise RuntimeError("Common interpolation draws diverged")
    dates = windows["local"]["input_dates"][-180:]
    near_zero = 1e-6 * max(float(s.target_std) for s in pair.scalers.values())
    metrics = paired_metrics(phi["regional"], phi["local"], dates, near_zero)
    return metrics, phi, results


def release_pair(pair, device):
    del pair
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_qa(args, events, processors, stamp, device):
    """Train-input-only integration precision check, not LSTM model selection."""
    records = []
    for scenario in args.scenarios:
        jobs = list(events[events.scenario == scenario].groupby("basin_id", sort=True))
        indices = np.unique(np.linspace(0, len(jobs) - 1, min(args.qa_basins, len(jobs)), dtype=int))
        for index in tqdm(indices, desc=f"QA {scenario}", unit="basin", dynamic_ncols=True):
            basin, frame = jobs[int(index)]
            pair = setup_pair(args, processors[scenario], scenario, basin, int(frame.target_fold.iloc[0]), device)
            dataset = _background_dataset(processors[scenario], [basin], "local", None, 365, 0)
            train = dataset.basins[0]
            candidates = np.unique(np.linspace(0, len(train.target_indices) - 1,
                                                min(args.qa_windows, len(train.target_indices)), dtype=int))
            for sample_index in tqdm(candidates, desc=f"QA Train windows | {basin}",
                                     unit="window", leave=False, dynamic_ncols=True):
                start = int(train.input_start_indices[sample_index])
                end = int(train.input_end_indices[sample_index]) + 1
                dates = train.dates[start:end]
                raw = _inverse_dynamic(train, pair.scalers["local"], train.dynamic[start:end])
                windows = {role: {"dynamic": standardize_raw(raw, pair.scalers[role], basin),
                                  "input_dates": dates, "static": pair.prepared[role].static}
                           for role in pair.models}
                seed = _stable_seed(args.seed, scenario, basin, str(dates[-1]), "QA")
                base_n = args.gradient_samples
                base = evaluate_pair(args, pair, windows, seed, base_n, device)[0]
                ref = evaluate_pair(args, pair, windows, seed, 2 * base_n, device)[0]
                repeat = evaluate_pair(args, pair, windows, seed + 1, base_n, device)[0]
                coarse = evaluate_pair(args, pair, windows, seed, max(1, base_n // 2), device)[0]
                for role in ("regional", "local"):
                    row = {"scenario": scenario, "basin_id": basin, "date": str(dates[-1]), "role": role,
                           "base_samples": base_n, "valid": base["pair_status"] == ref["pair_status"] == repeat["pair_status"] == "ok"}
                    for metric in ("P_share", "L90_steps"):
                        key = f"{role}_{metric}"
                        row[f"reference_diff_{metric}"] = abs(base[key] - ref[key])
                        row[f"repeat_diff_{metric}"] = abs(base[key] - repeat[key])
                        row[f"coarse_diff_{metric}"] = abs(coarse[key] - ref[key])
                    records.append(row)
            release_pair(pair, device)
    frame = pd.DataFrame(records)
    atomic_csv(args.output_dir / "numerical_qa.csv", frame)
    groups, passed = [], True
    for (scenario, role), group in frame.groupby(["scenario", "role"], sort=True):
        usable = group[group.valid]
        info = {"scenario": scenario, "role": role, "n_total": len(group), "n_valid": len(usable)}
        good = len(usable) >= max(1, int(np.ceil(0.8 * len(group))))
        failures = [] if good else [f"valid windows {len(usable)}/{len(group)} below 80%"]
        for comparison in ("reference", "repeat"):
            for metric, tolerance in (("P_share", 0.02), ("L90_steps", 5.0)):
                series = usable[f"{comparison}_diff_{metric}"]
                median = float(series.median()) if len(series) else None
                info[f"{comparison}_{metric}_median"] = median
                info[f"{comparison}_{metric}_q90"] = float(series.quantile(0.9)) if len(series) else None
                metric_passed = median is not None and median <= tolerance
                if not metric_passed:
                    failures.append(f"{comparison} {metric}: median={median}, limit={tolerance}")
                good = good and metric_passed
        info["passed"] = bool(good)
        info["failure_reasons"] = failures
        groups.append(info)
        tqdm.write(f"[QA {'PASSED' if good else 'FAILED'}] {scenario} | {role}" +
                   (" | " + "; ".join(failures) if failures else ""))
        passed = passed and good
    atomic_json(args.output_dir / "numerical_qa.json", {"config_hash": stamp, "passed": bool(passed),
                "gradient_sampling": args.gradient_sampling,
                "groups": groups, "targets": "Train input windows only; no target Q used",
                "thresholds": {"median_P_share_difference": 0.02, "median_L90_steps_difference": 5.0},
                "claim": "integration precision only, not physical agreement"})
    if not passed:
        raise ValueError("Numerical QA failed; inspect the failure reasons above and numerical_qa.csv/json. "
                         "Formal attribution was not started; review the diagnostics before increasing samples.")


def json_row(row):
    return {key: (value.item() if isinstance(value, np.generic) else value)
            if not isinstance(value, (float, np.floating)) or np.isfinite(value) else None
            for key, value in row.items()}


def event_output_path(output, scenario, basin, peak_date):
    return output / "events" / scenario / basin / f"{peak_date}.npz"


def saved_local_predictions(args, scenario, basin):
    path = args.runs_dir / scenario / "local" / basin / "test_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Completed Local model lacks saved Test predictions: {path}")
    frame = pd.read_csv(path, dtype={"basin_id": str})
    frame["basin_id"] = frame.basin_id.map(basin_id)
    frame = frame[frame.basin_id == basin].copy()
    frame["date"] = pd.to_datetime(frame.date).dt.strftime("%Y-%m-%d")
    if frame.date.duplicated().any():
        raise ValueError("Duplicate saved Local prediction dates")
    return dict(zip(frame.date, frame.Q_simulated_mm_day.astype(float)))


def run_events(args, events, processors, stamp, device):
    smoke = args.mode == "smoke"
    if smoke:
        parts = []
        for scenario in args.scenarios:
            candidates = events[events.scenario == scenario]
            ids = sorted(candidates.basin_id.unique())[:args.smoke_basins]
            parts.append(candidates[candidates.basin_id.isin(ids)].groupby("basin_id").head(args.smoke_events))
        events = pd.concat(parts, ignore_index=True)
        args.output_dir = args.output_dir / "smoke"
        atomic_csv(args.output_dir / "pairing_manifest.csv", events)
        atomic_json(args.output_dir / "run_config.json", {"config_hash": stamp, "smoke_only": True})
    else:
        qa = json.loads((args.output_dir / "numerical_qa.json").read_text(encoding="utf-8"))
        if qa.get("config_hash") != stamp or qa.get("passed") is not True:
            raise ValueError("Run requires a passing numerical QA with this exact configuration")
    existing = sum(event_output_path(args.output_dir, r.scenario, r.basin_id, r.peak_date).exists()
                   for r in events.itertuples()) if args.resume else 0
    fresh, cached, excluded, elapsed_compute = 0, 0, 0, 0.0
    with tqdm(total=len(events), desc="Paired attribution total", unit="event", dynamic_ncols=True,
              bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}, {postfix}]") as total:
        for (scenario, basin), group in events.groupby(["scenario", "basin_id"], sort=True):
            fold = int(group.target_fold.iloc[0])
            pair = None
            predictions = None
            basin_rows = []
            for event in tqdm(group.to_dict("records"), desc=f"{scenario} | Fold {fold}/10 | {basin}",
                              unit="peak", leave=False, dynamic_ncols=True):
                path = event_output_path(args.output_dir, scenario, basin, event["peak_date"])
                if path.exists():
                    if not args.resume:
                        raise ValueError(f"Output already exists; use --resume: {path}")
                    row = read_cached_event(path, stamp, event["event_id"])
                    cached += 1
                else:
                    if pair is None:
                        pair = setup_pair(args, processors[scenario], scenario, basin, fold, device)
                        predictions = saved_local_predictions(args, scenario, basin)
                    started = time.monotonic()
                    row = {key: event[key] for key in ("event_id", "scenario", "basin_id", "peak_date", "new_class", "target_fold", "regional_fold")}
                    try:
                        windows = paired_windows(pair, event)
                    except ValueError as exc:
                        # Retain the original event in coverage, even when no eligible target window exists.
                        if "No complete model input window" not in str(exc):
                            raise
                        row.update(pair_status="unavailable_window", detail=str(exc))
                        arrays = np.full((2, 180, 2), np.nan, dtype=np.float32)
                        days = np.full(180, np.iinfo(np.int64).min, dtype=np.int64)
                        indices = np.empty(0, dtype=np.int64)
                        alphas = np.empty(0, dtype=np.float32)
                    else:
                        seed = _stable_seed(args.seed, scenario, basin, event["peak_date"], "PAIRED_EVENT")
                        metrics, phi, result = evaluate_pair(args, pair, windows, seed, args.gradient_samples, device)
                        saved = predictions.get(event["peak_date"])
                        current = result["local"]["standard_prediction_mm_day"]
                        if saved is None or not np.isfinite(saved) or abs(current - saved) > _prediction_tolerance_mm_day(current, saved):
                            raise ValueError(f"Local saved prediction does not reproduce: {event['event_id']}")
                        near_zero = metrics["pair_status"] != "ok"
                        residual_large = any(abs(r["completeness_residual"]) >
                            max(0.05, 0.25 * abs(r["output_difference"])) for r in result.values())
                        retried = near_zero or residual_large
                        samples = args.gradient_samples
                        if retried:
                            before = metrics
                            samples *= 2
                            metrics, phi, result = evaluate_pair(args, pair, windows, seed + 1, samples, device)
                            stable = metrics["pair_status"] == before["pair_status"] == "ok" and all(
                                abs(metrics[f"{role}_{metric}"] - before[f"{role}_{metric}"]) <= tolerance
                                for role in ("regional", "local")
                                for metric, tolerance in (("P_share", 0.02), ("L90_steps", 5)))
                            if not stable and metrics["pair_status"] == "ok":
                                metrics["pair_status"] = "numerically_unstable"
                        row.update(metrics)
                        row.update(event_seed=seed, effective_event_seed=seed + int(retried),
                                   retry=bool(retried), gradient_samples=samples,
                                   gradient_sampling=args.gradient_sampling,
                                   background_size=args.background_size, saved_local_prediction_mm_day=saved,
                                   full_window_start=str(windows["local"]["input_dates"][0]),
                                   detail="", static_attribution=False)
                        for role, r in result.items():
                            scale = float(pair.scalers[role].target_std)
                            row[f"{role}_prediction_mm_day"] = r["standard_prediction_mm_day"]
                            row[f"{role}_backend_drift_mm_day"] = r["backend_drift_mm_day"]
                            row[f"{role}_completeness_residual_mm_day"] = float(r["completeness_residual"]) * scale
                            row[f"{role}_completeness_relative_error"] = float(r["completeness_relative_error"])
                        dates = windows["local"]["input_dates"][-180:]
                        days = dates.astype("datetime64[D]").astype(np.int64)
                        row["explained_calendar_span_days"] = int(days[-1] - days[0] + 1)
                        row["explained_window_continuous_days"] = bool(np.all(np.diff(days) == 1))
                        arrays = np.stack([phi["regional"], phi["local"]])
                        indices = np.asarray(result["regional"]["sampled_background_indices"], dtype=np.int64)
                        alphas = np.asarray(result["regional"]["sampled_alphas"], dtype=np.float32)
                    row = json_row(row)
                    _atomic_npz(path, config_hash=np.asarray(stamp), row_json=np.asarray(json.dumps(row, allow_nan=False)),
                                attribution_mm_day=arrays, input_date_days=days, sampled_background_indices=indices,
                                sampled_alphas=alphas)
                    elapsed_compute += time.monotonic() - started
                    fresh += 1
                basin_rows.append(row)
                excluded += row["pair_status"] != "ok"
                total.update()
                remaining = max(0, len(events) - existing - fresh)
                eta = f"{remaining * elapsed_compute / fresh / 60:.1f}min" if fresh else "warming up"
                total.set_postfix_str(f"new={fresh}, cached={cached}, flagged={excluded}, ETA_compute={eta}")
            basin_path = args.output_dir / "basins" / scenario / f"{basin}.csv"
            atomic_csv(basin_path, pd.DataFrame(basin_rows))
            atomic_json(basin_path.with_suffix(".json"), {"config_hash": stamp,
                        "n_events": len(basin_rows), "csv_sha256": sha256(basin_path)})
            atomic_json(args.output_dir / "progress.json", {"config_hash": stamp, "done": fresh + cached,
                        "total": len(events), "flagged": int(excluded), "last_basin": basin, "last_scenario": scenario})
            if pair is not None:
                release_pair(pair, device)
                pair = None
    atomic_json(args.output_dir / "completion.json", {"config_hash": stamp, "complete": True,
                "smoke_only": smoke, "n_original_events": len(events), "n_flagged": int(excluded),
                "fresh": fresh, "resumed": cached, "runtime_compute_seconds": elapsed_compute,
                "checkpoint_selection": "fixed epoch30, no Test selection",
                "background": "same target-basin Train windows for both seen models",
                "claim": "two dynamic attribution summaries; not physical truth or unseen validity"})


def main(argv=None):
    args = parse_args(argv)
    events = build_manifest(args)
    stamp, processors = audit(args, events)
    if args.mode == "audit":
        print(f"AUDIT OK: {len(events)} events, {events.basin_id.nunique()} basins, {len(args.scenarios)} directions")
        return 0
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; do not silently run the full experiment on CPU")
    if args.mode == "qa":
        prior_qa = args.output_dir / "numerical_qa.json"
        if args.resume and prior_qa.exists():
            previous = json.loads(prior_qa.read_text(encoding="utf-8"))
            if previous.get("config_hash") == stamp and previous.get("passed") is True:
                print("Numerical QA already passed for these exact inputs/settings; reusing it")
                return 0
        run_qa(args, events, processors, stamp, device)
    else:
        run_events(args, events, processors, stamp, device)
    print(f"Outputs: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
