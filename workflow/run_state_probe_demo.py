"""Six preselected basins, Early->Late, frozen Regional-seen/Local cell probes.

This entry point cannot launch the full 370-basin experiment. It never retrains Q.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from workflow.attribute_flood_peaks import _inverse_dynamic, _prediction_tolerance_mm_day
from workflow.experiment_splits import get_temporal_split
from workflow.hydrologic_response_core import SWE, caravan_index, read_physical
from workflow.lstm_baseline import StandardRainfallRunoffLSTM
from workflow.lstm_training import load_final_model
from workflow.paired_attribution_core import atomic_csv, atomic_json, atomic_write, basin_id, fingerprint, load_catalog, regional_seen_fold, sha256
from workflow.run_paired_attribution import checkpoint_paths, saved_local_predictions, validate_checkpoint
from workflow.standardize_lstm_data import FoldDataProcessor
from workflow.state_probe_core import (ALPHAS, SEEDS, VERSION, baseline_features, endpoint_table,
                              extract_states, fit_task, scores, snow_support)

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "outputs/state_probing/demo"
SCENARIO = "early_to_late"
SOURCES = ("workflow/run_state_probe_demo.py", "workflow/state_probe_core.py", "workflow/plot_state_probe_demo.py",
           "workflow/lstm_baseline.py", "workflow/lstm_training.py", "workflow/lstm_dataset.py", "workflow/standardize_lstm_data.py",
           "workflow/experiment_splits.py", "workflow/attribute_flood_peaks.py", "workflow/run_paired_attribution.py",
           "workflow/paired_attribution_core.py", "workflow/paired_scaler_compatibility.py", "workflow/hydrologic_response_core.py")


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_npz(path, **values):
    atomic_write(path, lambda stream: np.savez_compressed(stream, **values))


def verify_completion(directory, stamp):
    marker = directory / "complete.json"
    if not marker.exists():
        return False
    record = json.loads(marker.read_text(encoding="utf-8"))
    if record["config_hash"] != stamp:
        raise ValueError(f"Completion configuration differs: {marker}")
    for name, digest in record["files"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Completed output modified: {directory / name}")
    return True


def audit(args):
    selected = pd.read_csv(args.basin_list, dtype={"basin_id": str})
    ids = selected.basin_id.map(basin_id).tolist()
    if len(ids) != 6 or len(set(ids)) != 6:
        raise ValueError("This demo requires exactly six frozen distinct basins")
    events = load_catalog(args.events_file, args.cohort_file, scenarios=[SCENARIO])
    if set(ids) - set(events.basin_id):
        raise ValueError("Demo basin missing from the fixed 370-basin event cohort")
    events = events[events.basin_id.isin(ids)].copy()
    physical = caravan_index(args.caravan_dir, set(ids))
    folds_file = args.project_dir / "folds.csv"
    processor = FoldDataProcessor(args.project_dir / "sourceData", folds_file,
                                  args.project_dir / "scalers", get_temporal_split(SCENARIO))
    refs = {"basins": sha256(args.basin_list), "cohort": sha256(args.cohort_file),
            "events": sha256(args.events_file), "folds": sha256(folds_file), "files": {}}
    report = []
    for basin in tqdm(ids, desc="Audit demo basins", unit="basin", dynamic_ncols=True):
        try:
            fold = processor.fold_by_basin[basin]
            configs = []
            paths = {"source": processor.basin_files[basin], "physical": physical[basin],
                     "local_predictions": args.runs_dir / SCENARIO / "local" / basin / "test_predictions.csv"}
            for role, path in checkpoint_paths(args, SCENARIO, basin, fold).items():
                sfold = regional_seen_fold(fold) if role == "regional" else fold
                scaler = processor.scaler(sfold)
                if scaler.sequence_length != 365 or scaler.lead_days != 0:
                    raise ValueError("Expected original 365 retained rows and lead0")
                model, checkpoint = load_final_model(path, torch.device("cpu"))
                check = validate_checkpoint(checkpoint, SCENARIO, basin, fold, role, scaler)
                configs.append(checkpoint["model_config"])
                paths[role] = path
                paths[role + "_scaler"] = processor.scaler_path(sfold)
                paths[role + "_eligibility"] = processor.scaler_path(sfold).parent / scaler.eligibility_file
                del model, checkpoint
                report.append({"basin_id": basin, "role": role, "target_fold": fold,
                               "regional_fold": regional_seen_fold(fold), "status": "ok", "detail": check["status"]})
            for field in ("hidden_size", "dropout", "num_layers", "output_size"):
                if configs[0][field] != configs[1][field]:
                    raise ValueError(f"Model capacity differs: {field}")
            refs["files"][basin] = {name: sha256(path) for name, path in paths.items()}
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
            report.append({"basin_id": basin, "status": "error", "detail": str(exc)})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(args.output_dir / "model_audit.csv", pd.DataFrame(report))
    if any(r["status"] != "ok" for r in report):
        raise ValueError(f"Audit failed: {args.output_dir / 'model_audit.csv'}. No training started.")
    protocol = {"version": VERSION, "scenario": SCENARIO, "selected_basins": ids,
                "split": processor.temporal_split.as_dict(), "grid_calendar_days": 7, "window_rows": 365,
                "random_seeds": list(SEEDS), "ridge_alphas": list(ALPHAS), "physical_swe_unit": args.swe_unit,
                "batch_size": args.batch_size, "device": args.device, "cpu_threads": args.cpu_threads,
                "software": {"python": platform.python_version(), "torch": torch.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__},
                "sources": {name: sha256(ROOT / name) for name in SOURCES}, "inputs": refs,
                "scope": "six-basin demo; concurrent decodability, NOT proof of causal runoff mechanism"}
    stamp = fingerprint(protocol)
    path = args.output_dir / "run_config.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8"))["config_hash"] != stamp:
        raise ValueError("Configuration, software or inputs changed: choose a NEW output directory")
    atomic_json(path, {"config_hash": stamp, "protocol": protocol, "synthetic": False})
    atomic_csv(args.output_dir / "selected_basins.csv", selected)
    atomic_csv(args.output_dir / "selected_events.csv", events)
    return ids, events, processor, physical, stamp


def build_cache(args, basin, events, processor, physical_path, stamp, directory, scenario=SCENARIO):
    if processor.temporal_split.scenario_id != scenario:
        raise ValueError("State extraction scenario differs from processor")
    cache = directory / "states.npz"
    table_path = directory / "endpoints.csv"
    meta_path = directory / "extraction.json"
    if args.resume and cache.exists() and table_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["config_hash"] != stamp or meta["cache_sha256"] != sha256(cache) or meta["table_sha256"] != sha256(table_path):
            raise ValueError(f"State cache fingerprint differs: {directory}")
        table = pd.read_csv(table_path, parse_dates=["date", "window_start_date"])
        table["event_id"] = table.event_id.fillna("")
        table["full365_continuous"] = table.full365_continuous.astype(bool)
        with np.load(cache, allow_pickle=False) as saved:
            values = {name: saved[name] for name in saved.files}
        return table, values, meta
    before = time.perf_counter()
    fold = int(processor.fold_by_basin[basin])
    split = processor.temporal_split
    physical, physical_qa = read_physical(physical_path, args.swe_unit)
    table = None
    values, qa = {}, []
    same_input = None
    device = torch.device(args.device)
    input_seconds, extract_seconds = 0., 0.
    for role, path in checkpoint_paths(args, scenario, basin, fold).items():
        started = time.perf_counter()
        sfold = regional_seen_fold(fold) if role == "regional" else fold
        scaler = processor.scaler(sfold)
        model, checkpoint = load_final_model(path, device)
        validate_checkpoint(checkpoint, scenario, basin, fold, role, scaler)
        prepared = processor._prepare(basin, sfold, include_static=role == "regional")
        if table is None:
            table = endpoint_table(prepared.dates, events, split)
            good = table.status.eq("ok").to_numpy()
            positions = table.loc[good, "position"].to_numpy(int)
            values["input_date_days"] = np.stack([prepared.dates[p-364:p+1].astype("datetime64[D]").astype(np.int64) for p in positions])
            values["valid_table_rows"] = np.flatnonzero(good)
        else:
            other = endpoint_table(prepared.dates, events, split)
            pd.testing.assert_frame_equal(table, other)
        raw = _inverse_dynamic(prepared, scaler, prepared.dynamic)
        if same_input is not None and not np.allclose(raw, same_input, atol=2e-5, rtol=2e-4):
            raise ValueError("Regional/Local physical input rows differ")
        same_input = raw
        if "B" not in values:
            values["B"] = np.full((len(table), 12), np.nan)
            values["B"][good] = baseline_features(raw, positions, table.loc[good, "date"])
        if role == "local":
            saved = saved_local_predictions(args, scenario, basin)
            lookup = {str(d): i for i, d in enumerate(prepared.dates)}
            available = [d for d in sorted(saved) if d in lookup and lookup[d] >= 364]
            if len(available) < 3:
                raise ValueError("Need at least three original saved Test predictions for Q replay")
            replay_dates = [available[i] for i in np.linspace(0, len(available)-1, 3, dtype=int)]
            _, _, predicted = extract_states(model, prepared.dynamic, prepared.static,
                                               np.array([lookup[d] for d in replay_dates]), device, args.batch_size)
            for date, prediction in zip(replay_dates, scaler.inverse_target(predicted)):
                error = abs(prediction - saved[date])
                tolerance = _prediction_tolerance_mm_day(prediction, saved[date])
                if error > tolerance:
                    raise ValueError(f"Original Local Q replay fails: {basin}/{date}: {error} > {tolerance}")
                qa.append({"date": date, "error_mm_day": float(error), "tolerance_mm_day": float(tolerance)})
        input_seconds += time.perf_counter() - started
        for version in ("trained", *[f"random_{seed}" for seed in SEEDS]):
            started = time.perf_counter()
            if version == "trained":
                network = model
            else:
                seed = int(version.split("_")[-1])
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed)
                    network = StandardRainfallRunoffLSTM(model.config).to(device).eval()
            with tqdm(total=len(positions), desc=f"{basin} {role} {version}", unit="window", leave=False, dynamic_ncols=True) as bar:
                c, _, _ = extract_states(network, prepared.dynamic, prepared.static, positions, device, args.batch_size, bar)
            out = np.full((len(table), c.shape[1]), np.nan, dtype=np.float32)
            out[good] = c
            values[f"{role}_{version}"] = out
            extract_seconds += time.perf_counter() - started
            if network is not model:
                del network
        del model, checkpoint
    daily = physical.loc[split.train.start:split.train.end]
    eligibility = snow_support(daily[SWE])
    table["soil"] = physical.soil_0_1m.reindex(table.date).to_numpy()
    table["swe_log"] = np.log1p(physical[SWE].reindex(table.date).to_numpy())
    table["swe_mm"] = physical[SWE].reindex(table.date).to_numpy()
    values["physical_date_days"] = physical.index.to_numpy(dtype="datetime64[D]").astype(np.int64)
    values["physical_soil"] = physical.soil_0_1m.to_numpy(float)
    values["physical_swe_log"] = np.log1p(physical[SWE].to_numpy(float))
    meta = {"config_hash": stamp, "scenario": scenario, "basin_id": basin, "target_fold": fold, "regional_fold": regional_seen_fold(fold),
            "n_peaks_requested": int(table.peak.sum()), "n_peaks_with_window": int((table.peak & good).sum()),
            "physical_qa": physical_qa, "swe_support_train_only": eligibility, "Q_replay": qa,
            "input_load_and_replay_seconds": input_seconds, "state_extraction_seconds": extract_seconds,
            "extraction_wall_seconds": time.perf_counter()-before}
    save_npz(cache, **values)
    atomic_csv(table_path, table)
    meta.update(cache_sha256=sha256(cache), table_sha256=sha256(table_path))
    atomic_json(meta_path, clean(meta))
    return table, values, meta


def fit_basin(table, values, meta, directory, scenario=SCENARIO):
    started = time.perf_counter()
    split = get_temporal_split(scenario)
    physical_dates = pd.to_datetime(values["physical_date_days"], unit="D")
    records, predictions, cv, supports, models = [], [], [], [], {}
    for target in ("soil", "swe_log"):
        if target == "swe_log" and not meta["swe_support_train_only"]["eligible"]:
            supports.append({"basin_id": meta["basin_id"], "target": target, "status": "not_snow_informative_in_Train"})
            continue
        daily = pd.Series(values["physical_" + target], index=physical_dates)
        for role in ("regional", "local"):
            trained = values[role + "_trained"]
            features = {"B": values["B"], "c": trained, "B+c": np.column_stack([values["B"], trained])}
            features.update({f"B+random_{seed}": np.column_stack([values["B"], values[f"{role}_random_{seed}"]]) for seed in SEEDS})
            for task in ("raw", "anomaly"):
                tqdm.write(f"[FIT] {meta['basin_id']} {target} {role} {task} (Train-only CV)")
                y, pred, cv_rows, fits, support, seasonal = fit_task(table, daily, features, split.train.start, split.train.end, task)
                label = {"basin_id": meta["basin_id"], "target": target, "role": role, "task": task}
                cv.extend([{**label, **r} for r in cv_rows])
                supports.extend([{**label, **r} for r in support])
                models["/".join((target, role, task))] = fits
                train_sd = fits["B"].get("y_std", np.nan)
                for population in ("grid", "peaks"):
                    for continuity in ("all_windows", "continuous365"):
                        mask = table.split.eq("test") & table.status.eq("ok") & (table.grid if population == "grid" else table.peak)
                        if continuity == "continuous365":
                            mask &= table.full365_continuous
                        common = mask.to_numpy() & np.isfinite(y)
                        # All reported methods score on the same physical dates when supported.
                        for p in pred.values():
                            if np.isfinite(p).any():
                                common &= np.isfinite(p)
                        base = scores(y[common], pred["B"][common])
                        for name, p in pred.items():
                            metric = scores(y[common], p[common])
                            denominator = base["mse"] / train_sd**2 if train_sd > 1e-6 else np.nan
                            gain = 1-metric["mse"]/base["mse"] if np.isfinite(denominator) and denominator > 1e-12 else np.nan
                            records.append({**label, "population": population, "continuity": continuity, "readout": name,
                                            **metric, "gain_vs_B": gain,
                                            "fit_status": "reference" if name == "Seasonal" else fits[name]["status"]})
                for name, p in pred.items():
                    for i in np.flatnonzero(table.split.eq("test").to_numpy()):
                        predictions.append({**label, "readout": name, "date": str(table.date.iloc[i].date()),
                                            "grid": bool(table.grid.iloc[i]), "peak": bool(table.peak.iloc[i]),
                                            "event_id": table.event_id.iloc[i], "status": table.status.iloc[i],
                                            "full365_continuous": bool(table.full365_continuous.iloc[i]),
                                            "reference": y[i], "prediction": p[i], "seasonal": seasonal[i]})
    atomic_csv(directory / "metrics.csv", pd.DataFrame(records))
    atomic_csv(directory / "predictions.csv", pd.DataFrame(predictions))
    atomic_csv(directory / "cv.csv", pd.DataFrame(cv))
    atomic_csv(directory / "support.csv", pd.DataFrame(supports))
    atomic_json(directory / "readouts.json", clean(models))
    return time.perf_counter() - started


def summarize(args, ids):
    metrics, predicted, support, coverage, timing = [], [], [], [], []
    for basin in ids:
        directory = args.output_dir / "basins" / basin
        meta = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
        for name, target in (("metrics", metrics), ("predictions", predicted), ("support", support)):
            frame = pd.read_csv(directory / f"{name}.csv", dtype={"basin_id": str})
            target.append(frame)
        endpoints = pd.read_csv(directory / "endpoints.csv")
        for row in endpoints.loc[endpoints.peak].to_dict("records"):
            coverage.append({"basin_id": basin, "event_id": row["event_id"], "peak_date": row["date"],
                             "window_status": row["status"], "soil_reference_valid": np.isfinite(row["soil"]),
                             "swe_reference_valid": np.isfinite(row["swe_log"])})
        timing.append({"basin_id": basin, **meta["timing"]})
    metrics = pd.concat(metrics, ignore_index=True)
    atomic_csv(args.output_dir / "metrics.csv", metrics)
    atomic_csv(args.output_dir / "predictions.csv", pd.concat(predicted, ignore_index=True))
    atomic_csv(args.output_dir / "support.csv", pd.concat(support, ignore_index=True))
    atomic_csv(args.output_dir / "event_coverage.csv", pd.DataFrame(coverage))
    atomic_csv(args.output_dir / "timing.csv", pd.DataFrame(timing))
    keys = ["basin_id", "target", "task", "population", "continuity"]
    real = metrics[metrics.readout.eq("B+c")].pivot(index=keys, columns="role", values="gain_vs_B").reset_index()
    if {"regional", "local"}.issubset(real):
        real["regional_minus_local_gain"] = real.regional - real.local
    atomic_csv(args.output_dir / "paired_gain.csv", real)
    group_keys = ["target", "task", "role", "population", "continuity", "readout"]
    summary = metrics.groupby(group_keys).agg(n_basins=("gain_vs_B", "count"), median_gain=("gain_vs_B", "median"),
                   q25_gain=("gain_vs_B", lambda x: x.quantile(.25)), q75_gain=("gain_vs_B", lambda x: x.quantile(.75))).reset_index()
    atomic_csv(args.output_dir / "summary.csv", summary)
    from workflow.plot_state_probe_demo import plot_outputs
    plot_outputs(args.output_dir)
    archive = args.output_dir.parent / (args.output_dir.name + "_results.zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(args.output_dir.rglob("*")):
            if path.is_file() and path.suffix != ".npz":
                zipped.write(path, path.relative_to(args.output_dir))
    tqdm.write(f"Return this archive: {archive} ({archive.stat().st_size / 2**20:.1f} MiB)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("audit", "run", "plot"))
    p.add_argument("--project-dir", type=Path, default=ROOT)
    p.add_argument("--basin-list", type=Path, default=STAGE / "inputs/demo_basins_6.csv")
    p.add_argument("--cohort-file", type=Path, default=ROOT / "data/config/analysis_basins_370.csv")
    p.add_argument("--events-file", type=Path, default=ROOT / "data/flood_events.csv")
    p.add_argument("--caravan-dir", type=Path)
    p.add_argument("--swe-unit", choices=("mm", "m"), default="mm")
    p.add_argument("--output-dir", type=Path, default=STAGE / "outputs_demo6")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--cpu-threads", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if args.mode == "plot":
        from workflow.plot_state_probe_demo import plot_outputs
        plot_outputs(args.output_dir)
        return 0
    if args.caravan_dir is None or args.batch_size < 1 or args.cpu_threads < 1:
        p.error("Need --caravan-dir, positive --batch-size and --cpu-threads")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
    args.runs_dir = args.project_dir / "runs"
    torch.set_num_threads(args.cpu_threads)
    with threadpool_limits(limits=args.cpu_threads):
        ids, events, processor, physical, stamp = audit(args)
        if args.mode == "audit":
            return 0
        measured = []
        with tqdm(total=len(ids), desc="Probe demo total", unit="basin", dynamic_ncols=True) as total:
            for basin in ids:
                directory = args.output_dir / "basins" / basin
                if args.resume and verify_completion(directory, stamp):
                    tqdm.write(f"[CACHE] completed {basin}")
                    total.update()
                    continue
                if (directory / "complete.json").exists():
                    raise ValueError("Completed basin exists; use --resume or a NEW output directory")
                started = time.perf_counter()
                table, values, meta = build_cache(args, basin, events[events.basin_id.eq(basin)], processor, physical[basin], stamp, directory)
                fit_seconds = fit_basin(table, values, meta, directory)
                timing = {"wall_seconds_this_run": time.perf_counter()-started, "fit_seconds": fit_seconds,
                          "original_state_extraction_seconds": meta["state_extraction_seconds"],
                          "original_input_load_and_replay_seconds": meta["input_load_and_replay_seconds"]}
                outputs = ("states.npz", "endpoints.csv", "extraction.json", "metrics.csv", "predictions.csv", "cv.csv", "support.csv", "readouts.json")
                atomic_json(directory / "complete.json", {"config_hash": stamp, "timing": timing,
                            "files": {name: sha256(directory / name) for name in outputs}})
                total.update()
                measured.append(timing["wall_seconds_this_run"])
                remaining = (len(ids)-total.n)*float(np.mean(measured))
                total.set_postfix(last_seconds=f"{timing['wall_seconds_this_run']:.1f}", measured_ETA_min=f"{remaining/60:.1f}")
                tqdm.write(f"[COMPLETE] {basin}: {timing['wall_seconds_this_run']:.1f}s, {int(table.peak.sum())} original peaks attempted")
        summarize(args, ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
