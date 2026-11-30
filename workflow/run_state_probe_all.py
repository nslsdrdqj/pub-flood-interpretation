"""Frozen state probes for the fixed 370 basins and both temporal directions.

Same scientific readouts as the six-basin demo; no Q training, new SHAP, event
subsampling or outcome-dependent basin selection. Outputs are independent.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time
import zipfile

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from workflow.experiment_splits import get_temporal_split
from workflow.hydrologic_response_core import caravan_index
from workflow.lstm_training import load_final_model
from workflow.paired_attribution_core import (SCENARIOS, atomic_csv, atomic_json, basin_id,
    fingerprint, load_catalog, regional_seen_fold, sha256)
from workflow.run_paired_attribution import checkpoint_paths, validate_checkpoint
from workflow.run_state_probe_demo import SOURCES, build_cache, clean, fit_basin, verify_completion
from workflow.standardize_lstm_data import FoldDataProcessor
from workflow.state_probe_core import ALPHAS, SEEDS, VERSION

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "outputs/state_probing"
EXTRA_SOURCES = ("workflow/run_state_probe_all.py", "workflow/plot_state_probe_all.py")
OUTPUT_FILES = ("states.npz", "endpoints.csv", "extraction.json", "metrics.csv",
                "predictions.csv", "cv.csv", "support.csv", "readouts.json")


def job_directory(args, scenario, basin):
    return args.output_dir / "basins" / scenario / basin


def validate_population(ids, expected=370):
    ids = [basin_id(b) for b in ids]
    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError(f"Expected exactly {expected} unique fixed-cohort basins")
    return sorted(ids)


def audit(args):
    selected = pd.read_csv(args.basin_list, dtype={"basin_id": str})
    ids = validate_population(selected.basin_id)
    events = load_catalog(args.events_file, args.basin_list, scenarios=args.scenarios)
    physical = caravan_index(args.caravan_dir, set(ids))
    folds_file = args.project_dir / "folds.csv"
    processors = {s: FoldDataProcessor(args.project_dir / "sourceData", folds_file,
                  args.project_dir / "scalers", get_temporal_split(s)) for s in args.scenarios}
    references = {"cohort": sha256(args.basin_list), "events": sha256(args.events_file),
                  "folds": sha256(folds_file), "physical": {}, "data": {}, "weights": {},
                  "scalers": {}, "eligibility": {}, "local_predictions": {}}
    report, configurations = [], {}
    jobs = [(s, b) for s in args.scenarios for b in ids]
    for scenario, basin in tqdm(jobs, desc="Audit all paired models", unit="basin", dynamic_ncols=True):
        try:
            processor = processors[scenario]
            fold = int(processor.fold_by_basin[basin])
            if basin not in references["physical"]:
                references["physical"][basin] = sha256(physical[basin])
                references["data"][basin] = sha256(processor.basin_files[basin])
            capacities = []
            compatibility = {}
            for role, path in checkpoint_paths(args, scenario, basin, fold).items():
                sfold = regional_seen_fold(fold) if role == "regional" else fold
                scaler = processor.scaler(sfold)
                if scaler.sequence_length != 365 or scaler.lead_days != 0:
                    raise ValueError("Expected 365 retained input rows, lead0")
                key = f"{scenario}/{role}/" + (f"fold_{sfold:02d}" if role == "regional" else basin)
                if key not in configurations:
                    model, checkpoint = load_final_model(path, torch.device("cpu"))
                    # Metadata, not 740 full sets of weight tensors, remain in memory.
                    configurations[key] = {k: checkpoint[k] for k in
                        ("epoch", "model_config", "run_metadata", "scaler_reference") if k in checkpoint}
                    references["weights"][key] = sha256(path)
                    del model, checkpoint
                metadata = configurations[key]
                compatibility[role] = validate_checkpoint(metadata, scenario, basin, fold, role, scaler)["status"]
                capacities.append(metadata["model_config"])
                skey = f"{scenario}/fold_{sfold:02d}"
                if skey not in references["scalers"]:
                    spath = processor.scaler_path(sfold)
                    references["scalers"][skey] = sha256(spath)
                    references["eligibility"][skey] = sha256(spath.parent / scaler.eligibility_file)
            for name in ("hidden_size", "dropout", "num_layers", "output_size"):
                if capacities[0][name] != capacities[1][name]:
                    raise ValueError(f"Regional/Local capacity differs: {name}")
            references["local_predictions"][f"{scenario}/{basin}"] = sha256(
                args.runs_dir / scenario / "local" / basin / "test_predictions.csv")
            report.append({"scenario": scenario, "basin_id": basin, "target_fold": fold,
                           "regional_fold": regional_seen_fold(fold), "status": "ok", **compatibility})
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            report.append({"scenario": scenario, "basin_id": basin, "status": "error", "detail": str(exc)})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(args.output_dir / "model_audit.csv", pd.DataFrame(report))
    if any(r["status"] != "ok" for r in report):
        raise ValueError(f"Audit failed: {args.output_dir / 'model_audit.csv'}. No training started.")
    protocol = {"version": VERSION, "runner": "fixed370-both-directions-v1", "selected_basins": ids,
        "scenarios": args.scenarios, "grid_calendar_days": 7, "window_rows": 365,
        "random_seeds": list(SEEDS), "ridge_alphas": list(ALPHAS), "physical_swe_unit": args.swe_unit,
        "batch_size": args.batch_size, "device": args.device, "cpu_threads": args.cpu_threads,
        "splits": {s: get_temporal_split(s).as_dict() for s in args.scenarios},
        "software": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "sources": {p: sha256(ROOT / p) for p in (*SOURCES, *EXTRA_SOURCES)}, "inputs": references,
        "scope": "fixed historical Test-selected cohort; concurrent storage decodability, not causal runoff proof"}
    stamp = fingerprint(protocol)
    path = args.output_dir / "run_config.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8"))["config_hash"] != stamp:
        raise ValueError("Inputs/configuration/software changed; use a NEW output directory")
    atomic_json(path, {"config_hash": stamp, "protocol": protocol, "synthetic": False})
    atomic_csv(args.output_dir / "selected_basins.csv", selected)
    atomic_csv(args.output_dir / "selected_events.csv", events)
    return jobs, events, processors, physical, stamp


def run_jobs(args, jobs, events, processors, physical, stamp):
    measured, cached = [], 0
    with tqdm(total=len(jobs), desc="Probe all total", unit="basin-direction", dynamic_ncols=True) as total:
        for scenario, basin in jobs:
            directory = job_directory(args, scenario, basin)
            if args.resume and verify_completion(directory, stamp):
                cached += 1
                total.update()
                total.set_postfix(cached=cached, ETA="awaiting new timed job")
                continue
            if (directory / "complete.json").exists():
                raise ValueError("Completed job exists; use --resume or a NEW output directory")
            before = time.perf_counter()
            part = events[events.scenario.eq(scenario) & events.basin_id.eq(basin)]
            table, values, meta = build_cache(args, basin, part, processors[scenario], physical[basin], stamp, directory, scenario=scenario)
            seconds_fit = fit_basin(table, values, meta, directory, scenario=scenario)
            timing = {"wall_seconds_this_run": time.perf_counter()-before, "fit_seconds": seconds_fit,
                      "original_state_extraction_seconds": meta["state_extraction_seconds"],
                      "original_input_load_and_replay_seconds": meta["input_load_and_replay_seconds"]}
            atomic_json(directory / "complete.json", {"config_hash": stamp, "scenario": scenario,
                "basin_id": basin, "timing": timing, "files": {name: sha256(directory / name) for name in OUTPUT_FILES}})
            measured.append(timing["wall_seconds_this_run"])
            total.update()
            uncompleted = sum(not (job_directory(args, s, b) / "complete.json").exists() for s, b in jobs[total.n:])
            eta = float(np.mean(measured)) * uncompleted / 60
            total.set_postfix(cached=cached, new=len(measured), measured_ETA_min=f"{eta:.1f}")
            tqdm.write(f"[COMPLETE] {scenario} {basin} {timing['wall_seconds_this_run']:.1f}s; "
                       f"all {int(table.peak.sum())} original peaks attempted")


def summarize(args):
    config = json.loads((args.output_dir / "run_config.json").read_text(encoding="utf-8"))
    stamp, protocol = config["config_hash"], config["protocol"]
    scenarios, ids = protocol["scenarios"], protocol["selected_basins"]
    jobs = [(s, b) for s in scenarios for b in ids]
    metrics, support, coverage, timing = [], [], [], []
    for scenario, basin in tqdm(jobs, desc="Verify and summarize", unit="job", dynamic_ncols=True):
        directory = job_directory(args, scenario, basin)
        if not verify_completion(directory, stamp):
            raise ValueError(f"Incomplete job; no partial full-cohort summary: {scenario}/{basin}")
        for filename, target in (("metrics", metrics), ("support", support)):
            frame = pd.read_csv(directory / f"{filename}.csv", dtype={"basin_id": str})
            frame["scenario"] = scenario
            target.append(frame)
        endpoints = pd.read_csv(directory / "endpoints.csv")
        extraction = json.loads((directory / "extraction.json").read_text(encoding="utf-8"))
        complete = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
        for row in endpoints.loc[endpoints.peak].to_dict("records"):
            coverage.append({"scenario": scenario, "basin_id": basin, "event_id": row["event_id"],
                "peak_date": row["date"], "window_status": row["status"],
                "soil_reference_valid": np.isfinite(row["soil"]), "swe_reference_valid": np.isfinite(row["swe_log"]),
                "swe_Train_eligible": extraction["swe_support_train_only"]["eligible"]})
        timing.append({"scenario": scenario, "basin_id": basin, **complete["timing"]})
    metrics = pd.concat(metrics, ignore_index=True)
    event_coverage = pd.DataFrame(coverage)
    expected = pd.read_csv(args.output_dir / "selected_events.csv")
    if len(expected) != len(event_coverage) or set(expected.event_id) != set(event_coverage.event_id):
        raise ValueError("Original event coverage mismatch: no event subsampling permitted")
    atomic_csv(args.output_dir / "metrics.csv", metrics)
    atomic_csv(args.output_dir / "support.csv", pd.concat(support, ignore_index=True))
    atomic_csv(args.output_dir / "event_coverage.csv", event_coverage)
    atomic_csv(args.output_dir / "timing.csv", pd.DataFrame(timing))
    keys = ["scenario", "basin_id", "target", "task", "population", "continuity"]
    trained = metrics[metrics.readout.eq("B+c")].pivot(index=keys, columns="role", values="gain_vs_B").reset_index()
    trained["regional_minus_local_gain"] = trained.regional - trained.local
    atomic_csv(args.output_dir / "paired_gain.csv", trained)
    contrast_keys = keys + ["role"]
    control = metrics.pivot(index=contrast_keys, columns="readout", values="gain_vs_B").reset_index()
    random_cols = [f"B+random_{seed}" for seed in SEEDS]
    control["random_median_gain"] = control[random_cols].median(axis=1)
    control["trained_minus_random_median_gain"] = control["B+c"] - control.random_median_gain
    control["trained_minus_mismatch_gain"] = control["B+c"] - control["B+c_mismatched"]
    atomic_csv(args.output_dir / "control_contrasts.csv", control)
    group = ["scenario", "target", "task", "role", "population", "continuity", "readout"]
    summary = metrics.groupby(group).agg(n_basins=("gain_vs_B", "count"), median_gain=("gain_vs_B", "median"),
        q25_gain=("gain_vs_B", lambda x: x.quantile(.25)), q75_gain=("gain_vs_B", lambda x: x.quantile(.75)),
        median_R2=("R2", "median"), median_RMSE=("RMSE", "median")).reset_index()
    atomic_csv(args.output_dir / "summary.csv", summary)
    # Never concatenate every long prediction table into RAM or duplicate it on disk.
    # Per-job predictions remain in the archive and are the source for subsequent work.
    from workflow.plot_state_probe_all import plot_outputs
    plot_outputs(args.output_dir)
    archive = args.output_dir.parent / (args.output_dir.name + "_results.zip")
    paths = sorted(p for p in args.output_dir.rglob("*") if p.is_file() and p.suffix in (".csv", ".json", ".md", ".png", ".pdf", ".svg"))
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zipped:
        for path in tqdm(paths, desc="Pack return archive", unit="file", dynamic_ncols=True):
            zipped.write(path, path.relative_to(args.output_dir))
    tqdm.write(f"Return archive: {archive} ({archive.stat().st_size/2**20:.1f} MiB)")
    return archive


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "run", "summarize"))
    parser.add_argument("--project-dir", type=Path, default=ROOT)
    parser.add_argument("--basin-list", type=Path, default=ROOT / "data/config/analysis_basins_370.csv")
    parser.add_argument("--events-file", type=Path, default=ROOT / "data/flood_events.csv")
    parser.add_argument("--caravan-dir", type=Path)
    parser.add_argument("--swe-unit", choices=("mm", "m"), default="mm")
    parser.add_argument("--scenarios", choices=SCENARIOS, nargs="+", default=list(SCENARIOS))
    parser.add_argument("--output-dir", type=Path, default=STAGE / "outputs_all370_both")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if len(set(args.scenarios)) != len(args.scenarios) or args.batch_size < 1 or args.cpu_threads < 1:
        parser.error("Need distinct scenarios and positive batch size / CPU threads")
    if args.mode != "summarize" and args.caravan_dir is None:
        parser.error("Need --caravan-dir for audit/run")
    args.runs_dir = args.project_dir / "runs"
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.mode == "summarize":
        summarize(args)
        return 0
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA unavailable; no silent CPU fallback")
    torch.set_num_threads(args.cpu_threads)
    with threadpool_limits(limits=args.cpu_threads):
        jobs, events, processors, physical, stamp = audit(args)
        if args.mode == "audit":
            return 0
        run_jobs(args, jobs, events, processors, physical, stamp)
        summarize(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
