"""Fixed370, both directions: pre-rain states and windowed event runoff coefficients.

Run on the computation computer. Original models/data/results are read-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import platform
import time
import zipfile

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from workflow.experiment_splits import get_temporal_split
from workflow.hydrologic_response_core import SWE, caravan_index, read_physical
from workflow.lstm_baseline import StandardRainfallRunoffLSTM
from workflow.lstm_training import load_final_model
from workflow.paired_attribution_core import atomic_csv, atomic_json, fingerprint, regional_seen_fold, sha256
from workflow.rain_runoff_probe_core import (VERSION, VARIANTS, METHODS, SETTINGS, EventTargets,
    daily_frame, rain_events, response_end, fit_event_readouts, score_readouts)
from workflow.run_paired_attribution import checkpoint_paths, validate_checkpoint
from workflow.run_state_probe_demo import clean, save_npz
from workflow.run_state_probe_three_targets import load_events, validate_config, verify_files
from workflow.standardize_lstm_data import FoldDataProcessor, read_basin_frame
from workflow.state_probe_core import SEEDS, baseline_features, extract_states

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT/"outputs/state_probing"
SCENARIOS = ("early_to_late", "late_to_early")
ROLES = ("regional", "local")
CACHE_FILES = ["events.csv", "states.npz", "state_qa.json"]
JOB_FILES = CACHE_FILES + ["state_complete.json", "metrics.csv", "peak_coverage.csv", "labels.csv",
                          "predictions.csv", "readouts.json", "cv.csv", "support.csv"]


def check_completed(directory, marker_name, stamp, files, source_hash):
    marker_path = directory/marker_name
    if not marker_path.exists():
        return False
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker["config_hash"] != stamp or marker["source_marker_sha256"] != source_hash:
        raise ValueError(f"Cache definition/source changed: {directory}; use a NEW output directory")
    verify_files(directory, marker, files)
    return True


def audit(args, config, ids, processors, physical):
    protocol = config["protocol"]
    refs, report, loaded = protocol["inputs"], [], {}
    if sha256(ROOT/"folds.csv") != refs["folds"]:
        raise ValueError("Original folds.csv changed")
    for basin in tqdm(ids, desc="Audit input files", unit="basin", dynamic_ncols=True):
        if sha256(processors[SCENARIOS[0]].basin_files[basin]) != refs["data"][basin]:
            raise ValueError(f"Original CAMELS file changed: {basin}")
        if sha256(physical[basin]) != refs["physical"][basin]:
            raise ValueError(f"Original Caravan file changed: {basin}")
    for scenario, basin in tqdm([(s, b) for b in ids for s in SCENARIOS], desc="Audit paired models", unit="job", dynamic_ncols=True):
        try:
            original = args.source_dir/"basins"/scenario/basin
            marker = json.loads((original/"complete.json").read_text(encoding="utf-8"))
            if marker["config_hash"] != config["config_hash"]:
                raise ValueError("Original cache config differs")
            verify_files(original, marker, ["states.npz", "endpoints.csv", "extraction.json"])
            processor = processors[scenario]
            fold = int(processor.fold_by_basin[basin])
            capacities = []
            for role, path in checkpoint_paths(args, scenario, basin, fold).items():
                sfold = regional_seen_fold(fold) if role == "regional" else fold
                scaler = processor.scaler(sfold)
                skey = f"{scenario}/fold_{sfold:02d}"
                if sha256(processor.scaler_path(sfold)) != refs["scalers"][skey]:
                    raise ValueError("Original scaler changed")
                if sha256(processor.scaler_path(sfold).parent/scaler.eligibility_file) != refs["eligibility"][skey]:
                    raise ValueError("Original eligibility changed")
                key = f"{scenario}/{role}/"+(f"fold_{sfold:02d}" if role == "regional" else basin)
                if key not in loaded:
                    if sha256(path) != refs["weights"][key]:
                        raise ValueError("Original checkpoint changed")
                    model, checkpoint = load_final_model(path, torch.device("cpu"))
                    loaded[key] = {k: checkpoint[k] for k in ("epoch", "model_config", "run_metadata", "scaler_reference") if k in checkpoint}
                    del model, checkpoint
                validation = validate_checkpoint(loaded[key], scenario, basin, fold, role, scaler)
                capacities.append(loaded[key]["model_config"])
                if scaler.sequence_length != 365 or scaler.lead_days != 0:
                    raise ValueError("Expected original 365-row lead0 model")
            for name in ("hidden_size", "dropout", "num_layers", "output_size"):
                if capacities[0][name] != capacities[1][name]:
                    raise ValueError("Regional/Local model capacities differ")
            report.append(dict(scenario=scenario, basin_id=basin, status="ok", detail=validation["status"]))
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
            report.append(dict(scenario=scenario, basin_id=basin, status="failed", detail=str(error)))
    frame = pd.DataFrame(report)
    atomic_csv(args.output_dir/"model_audit.csv", frame)
    if frame.status.ne("ok").any():
        raise ValueError("Audit failed; inspect model_audit.csv. No LSTM training was started.")


def state_table(events, dates, split):
    result = events.copy()
    dates = pd.DatetimeIndex(dates)
    positions = dates.get_indexer(pd.DatetimeIndex(result.pre_date))
    result["position"] = positions
    result["window_start_date"] = pd.NaT
    result["state_status"] = np.where(positions < 0, "missing_pre_rain_input_day",
                                      np.where(positions < 364, "short_window", "ok"))
    good = positions >= 364
    result.loc[good, "window_start_date"] = dates[positions[good]-364].to_numpy()
    train = result.rain_start.between(split.train.start, split.train.end)
    test = result.rain_start.between(split.test.start, split.test.end)
    result["split"] = np.where(train, "train", np.where(test, "test", "outside"))
    result.loc[train & good & (result.window_start_date < pd.Timestamp(split.train.start)), "state_status"] = "window_crosses_train_start"
    return result


def extract_event_cache(args, basin, scenario, processor, daily, directory, stamp, source_hash):
    if check_completed(directory, "state_complete.json", stamp, CACHE_FILES, source_hash):
        table = pd.read_csv(directory/"events.csv", parse_dates=["rain_start", "rain_end", "pre_date", "next_start", "window_start_date"])
        with np.load(directory/"states.npz", allow_pickle=False) as saved:
            states = {name: saved[name] for name in saved.files}
        return table, states
    events = rain_events(daily)
    bounds = [processor.temporal_split.train, processor.temporal_split.test]
    events = events[events.rain_start.between(min(p.start for p in bounds), max(p.end for p in bounds))].reset_index(drop=True)
    if events.empty:
        raise ValueError(f"No identifiable rain events: {basin}; inspect source data")
    original = args.source_dir/"basins"/scenario/basin
    prior_table = pd.read_csv(original/"endpoints.csv", parse_dates=["date"])
    prior_meta = json.loads((original/"extraction.json").read_text(encoding="utf-8"))
    if prior_meta["scenario"] != scenario or prior_meta["basin_id"] != basin:
        raise ValueError("Original extraction metadata differs")
    with np.load(original/"states.npz", allow_pickle=False) as cache:
        cached = {name: cache[name] for name in cache.files if name == "B" or name.startswith(("regional_", "local_"))}
    old_lookup = {pd.Timestamp(d): i for i, d in enumerate(prior_table.date) if prior_table.status.iloc[i] == "ok"}
    fold, device = int(processor.fold_by_basin[basin]), torch.device(args.device)
    states, qa, table, reference_raw, reference_dates = {}, [], None, None, None
    for role, path in checkpoint_paths(args, scenario, basin, fold).items():
        sfold = regional_seen_fold(fold) if role == "regional" else fold
        scaler = processor.scaler(sfold)
        model, checkpoint = load_final_model(path, device)
        validate_checkpoint(checkpoint, scenario, basin, fold, role, scaler)
        prepared = processor._prepare(basin, sfold, include_static=role == "regional")
        dates = pd.DatetimeIndex(prepared.dates)
        raw = prepared.dynamic*np.asarray(scaler.dynamic_std_by_basin[basin], np.float32)+np.asarray(scaler.dynamic_mean_by_basin[basin], np.float32)
        if table is None:
            table = state_table(events, dates, processor.temporal_split)
            reference_raw, reference_dates = raw, dates
            good = table.state_status.eq("ok").to_numpy()
            indices = np.flatnonzero(good)
            positions = table.loc[good, "position"].to_numpy(int)
            states["Bpre"] = np.full((len(table), 12), np.nan)
            states["Bpre"][good] = baseline_features(raw, positions, table.loc[good, "pre_date"])
        elif not dates.equals(reference_dates) or not np.allclose(raw, reference_raw, atol=2e-5, rtol=2e-4):
            raise ValueError("Paired models do not have identical physical input dates/P/T")
        matches = [(i, old_lookup[pd.Timestamp(table.pre_date.iloc[i])]) for i in indices if pd.Timestamp(table.pre_date.iloc[i]) in old_lookup]
        if matches:
            new_rows, old_rows = np.asarray(matches, int).T
            if not np.allclose(states["Bpre"][new_rows], cached["B"][old_rows], rtol=2e-5, atol=2e-5):
                raise ValueError("Cached baseline does not reproduce original input windows")
        else:
            new_rows, old_rows = np.array([], int), np.array([], int)
        # Trained forward also supplies the otherwise uncached Qpre head control.
        with tqdm(total=len(positions), desc=f"{basin} {role} trained", unit="window", leave=False, dynamic_ncols=True) as bar:
            c, _, q = extract_states(model, prepared.dynamic, prepared.static, positions, device, args.batch_size, bar)
        states[role+"_trained"] = np.full((len(table), model.config.hidden_size), np.nan, np.float32)
        states[role+"_trained"][indices] = c
        states[role+"_Qpre"] = np.full(len(table), np.nan)
        states[role+"_Qpre"][indices] = scaler.inverse_target(q)
        qa.append(dict(role=role, n_pre_rain_windows=len(indices), n_prior_cache_matches=len(matches),
                       max_cached_c_absolute_difference=float(np.max(np.abs(states[role+"_trained"][new_rows]-cached[role+"_trained"][old_rows]))) if matches else None))
        for seed in SEEDS:
            key = f"{role}_random_{seed}"
            result = np.full((len(table), model.config.hidden_size), np.nan, np.float32)
            result[new_rows] = cached[key][old_rows]
            missing = np.setdiff1d(indices, new_rows)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                network = StandardRainfallRunoffLSTM(model.config).to(device).eval()
            with tqdm(total=len(missing), desc=f"{basin} {role} random {seed}", unit="window", leave=False, dynamic_ncols=True) as bar:
                random_c, _, _ = extract_states(network, prepared.dynamic, prepared.static,
                                               table.position.to_numpy(int)[missing], device, args.batch_size, bar)
            result[missing] = random_c
            states[key] = result
            del network
        del model, checkpoint
    atomic_csv(directory/"events.csv", table)
    save_npz(directory/"states.npz", **states)
    atomic_json(directory/"state_qa.json", clean({"pre_date": "rain_start minus one calendar day", "roles": qa,
        "no_Q_training": True, "Qpre_unit": "mm/day", "random_cache_reused": True}))
    atomic_json(directory/"state_complete.json", {"config_hash": stamp, "source_marker_sha256": source_hash,
        "files": {name: sha256(directory/name) for name in CACHE_FILES}})
    return table, states


def match_peaks(events, catalog, variant):
    result = events.copy()
    result["n_original_peaks"] = 0
    for cls in (1, 2, 3):
        result[f"has_class_{cls}"] = False
    starts = pd.DatetimeIndex(result.rain_start)
    stops = [response_end(event, VARIANTS[variant][1])[0] for event in result.itertuples()]
    rows = []
    for peak in catalog.itertuples():
        date = pd.Timestamp(peak.peak_date)
        position = starts.searchsorted(date, side="right")-1
        matched = position >= 0 and date <= stops[position]
        if matched:
            result.loc[position, "n_original_peaks"] += 1
            result.loc[position, f"has_class_{peak.new_class}"] = True
        rows.append(dict(event_id=peak.event_id, peak_date=peak.peak_date, new_class=int(peak.new_class),
            storm_id=result.storm_id.iloc[position] if matched else "", storm_row=position if matched else -1,
            match_status="matched" if matched else "no_paired_rain_window"))
    return result, pd.DataFrame(rows)


def fit_job(table, states, daily, swe, catalog, scenario, basin):
    split, factory = get_temporal_split(scenario), EventTargets(daily, table, swe)
    metrics, coverage, labels_out, prediction_out, support_out, cv_out, model_out = [], [], [], [], [], [], {}
    for variant in VARIANTS:
        events, covered = match_peaks(table, catalog, variant)
        covered["target_status"] = "no_paired_rain_window"
        covered["snow_status"] = "not_matched"
        covered["state_status"] = "not_matched"
        covered["shared_score_available"] = False
        covered["rain_free_score_available"] = False
        labels = factory.block(split.test.start, split.test.end, variant)
        outputs = {}
        for role in ROLES:
            pred, models, support, cv = fit_event_readouts(events, states, factory, split, variant, role)
            scored, common = score_readouts(events, labels, pred, models)
            scored = scored.assign(scenario=scenario, basin_id=basin, variant=variant, role=role)
            metrics.append(scored)
            support_out.append(support.assign(variant=variant, role=role))
            cv_out.append(cv.assign(variant=variant, role=role))
            outputs[role] = (scored, common)
            model_out[f"{variant}/{role}"] = models
            test = events.split.eq("test").to_numpy()
            frame = events.loc[test, ["storm_id", "rain_start", "pre_date"]].copy()
            frame["reference"] = labels.coefficient.to_numpy()[test]
            frame["variant"], frame["role"] = variant, role
            for name, prediction in pred.items():
                frame[name] = prediction[test]
            prediction_out.append(frame)
        if not np.array_equal(outputs["regional"][1], outputs["local"][1]):
            raise ValueError("Regional/Local common evaluation events differ")
        r, l = outputs["regional"][0], outputs["local"][0]
        if not np.allclose(r.baseline_mse, l.baseline_mse, equal_nan=True, atol=1e-12, rtol=1e-10):
            raise ValueError("Paired event-weather baseline differs")
        for row in covered.itertuples():
            if row.storm_row >= 0:
                i = row.storm_row
                covered.loc[row.Index, "target_status"] = labels.target_status.iloc[i]
                covered.loc[row.Index, "snow_status"] = labels.snow_status.iloc[i]
                covered.loc[row.Index, "state_status"] = events.state_status.iloc[i]
                covered.loc[row.Index, "shared_score_available"] = bool(outputs["regional"][1][i])
                covered.loc[row.Index, "rain_free_score_available"] = bool(outputs["regional"][1][i] and labels.snow_status.iloc[i] == "snow_free")
        coverage.append(covered.assign(scenario=scenario, basin_id=basin, variant=variant))
        take = events.split.eq("test")
        label_frame = pd.concat([events.loc[take].reset_index(drop=True), labels.loc[take].drop(columns="storm_id").reset_index(drop=True)], axis=1)
        labels_out.append(label_frame.assign(scenario=scenario, basin_id=basin, variant=variant,
            coefficient_gt_one=label_frame.coefficient.gt(1)))
    return {"metrics.csv": pd.concat(metrics, ignore_index=True), "peak_coverage.csv": pd.concat(coverage, ignore_index=True),
            "labels.csv": pd.concat(labels_out, ignore_index=True), "predictions.csv": pd.concat(prediction_out, ignore_index=True),
            "support.csv": pd.concat(support_out, ignore_index=True), "cv.csv": pd.concat(cv_out, ignore_index=True)}, model_out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT/"outputs/state_probing/outputs_all370_both")
    parser.add_argument("--caravan-dir", type=Path, default=ROOT / "data/caravan")
    parser.add_argument("--output-dir", type=Path, default=STAGE/"outputs_event_response370_both")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--smoke-basins", type=int, default=0)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.batch_size < 1 or args.cpu_threads < 1 or not 0 <= args.smoke_basins <= 370:
        raise ValueError("Invalid batch/thread/smoke count")
    args.source_dir, args.output_dir = args.source_dir.resolve(), args.output_dir.resolve()
    if args.smoke_basins:
        args.output_dir = args.output_dir.with_name(args.output_dir.name+f"_smoke{args.smoke_basins}")
    if args.output_dir == ROOT or args.source_dir == args.output_dir or args.source_dir in args.output_dir.parents or args.output_dir in args.source_dir.parents:
        raise ValueError("Use a NEW separate output directory")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not (args.output_dir/"run_config.json").exists():
        raise ValueError("Nonempty unrelated output directory; select a NEW one")
    config = json.loads((args.source_dir/"run_config.json").read_text(encoding="utf-8"))
    validate_config(config, ROOT)
    events = load_events(args.source_dir, config["protocol"], ROOT)
    ids = list(config["protocol"]["selected_basins"])
    if args.smoke_basins:
        ids = sorted(ids)[:args.smoke_basins]
        events = events[events.basin_id.isin(ids)].copy()
    args.runs_dir = ROOT/"runs"
    processors = {s: FoldDataProcessor(ROOT/"sourceData", ROOT/"folds.csv", ROOT/"scalers", get_temporal_split(s)) for s in SCENARIOS}
    physical = caravan_index(args.caravan_dir, set(ids))
    sources = ["workflow/rain_runoff_probe_core.py", "workflow/run_rain_runoff_probe.py", "workflow/plot_rain_runoff_probe.py"]
    settings = dict(version=VERSION, source_config_hash=config["config_hash"], source_config_sha256=sha256(args.source_dir/"run_config.json"),
        events_sha256=sha256(args.source_dir/"selected_events.csv"), selected_basins=ids, scenarios=list(SCENARIOS),
        smoke_basins=args.smoke_basins, definitions=SETTINGS, variants=VARIANTS, device=args.device, batch_size=args.batch_size,
        cpu_threads=args.cpu_threads, sources={name: sha256(ROOT/name) for name in sources},
        software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__))
    stamp = fingerprint(settings)
    config_path = args.output_dir/"run_config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8"))["config_hash"] != stamp:
        raise ValueError("Input/definition/code/runtime changed; use a NEW output directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(config_path, dict(config_hash=stamp, protocol=settings, synthetic=False))
    atomic_csv(args.output_dir/"selected_events.csv", events)
    audit(args, config, ids, processors, physical)
    if args.audit_only:
        print("Audit passed. No state extraction, probe fitting or LSTM training started.", flush=True)
        return 0
    if args.device == "cuda" and not torch.cuda.is_available() and not args.summarize_only:
        raise ValueError("CUDA unavailable; set -Device cpu explicitly, or use the computation computer")
    torch.set_num_threads(args.cpu_threads)
    metrics, covers, labels, timings = [], [], [], []
    jobs, cached = [(s, b) for b in ids for s in SCENARIOS], 0
    started = time.perf_counter()
    with threadpool_limits(limits=args.cpu_threads), tqdm(total=len(jobs), desc="Event response total", unit="basin-direction", dynamic_ncols=True) as bar:
        for scenario, basin in jobs:
            before = time.perf_counter()
            original, directory = args.source_dir/"basins"/scenario/basin, args.output_dir/"basins"/scenario/basin
            original_hash = sha256(original/"complete.json")
            if check_completed(directory, "complete.json", stamp, JOB_FILES, original_hash):
                cached += 1
            else:
                if args.summarize_only:
                    raise ValueError(f"Cannot summarize incomplete job: {scenario}/{basin}")
                processor = processors[scenario]
                fold = int(processor.fold_by_basin[basin])
                raw = read_basin_frame(processor.basin_files[basin], processor.scaler(fold).source_columns)
                daily = daily_frame(raw)
                snow, _ = read_physical(physical[basin], config["protocol"]["physical_swe_unit"])
                table, states = extract_event_cache(args, basin, scenario, processor, daily, directory, stamp, original_hash)
                own = events[events.scenario.eq(scenario) & events.basin_id.eq(basin)]
                frames, models = fit_job(table, states, daily, snow[SWE], own, scenario, basin)
                for name, frame in frames.items():
                    atomic_csv(directory/name, frame)
                atomic_json(directory/"readouts.json", clean(models))
                refs = config["protocol"]["inputs"]
                if sha256(processor.basin_files[basin]) != refs["data"][basin] or sha256(physical[basin]) != refs["physical"][basin]:
                    raise ValueError("Inputs changed during job; completion not recorded")
                if sha256(original/"complete.json") != original_hash:
                    raise ValueError("Original source cache changed during job")
                atomic_json(directory/"complete.json", {"config_hash": stamp, "source_marker_sha256": original_hash,
                    "files": {name: sha256(directory/name) for name in JOB_FILES}})
                timings.append(time.perf_counter()-before)
            metrics.append(pd.read_csv(directory/"metrics.csv", dtype={"basin_id": str}))
            covers.append(pd.read_csv(directory/"peak_coverage.csv", dtype={"basin_id": str}))
            labels.append(pd.read_csv(directory/"labels.csv", dtype={"basin_id": str}))
            bar.update()
            eta = np.mean(timings)*(len(jobs)-bar.n)/60 if timings else np.nan
            bar.set_postfix(basin=basin, direction=scenario, cached=cached, measured_ETA_min=f"{eta:.1f}")
    atomic_csv(args.output_dir/"metrics.csv", pd.concat(metrics, ignore_index=True))
    all_coverage = pd.concat(covers, ignore_index=True)
    if len(all_coverage) != len(events)*len(VARIANTS) or all_coverage.duplicated(["event_id", "variant"]).any():
        raise ValueError("Original peak coverage is incomplete/duplicated")
    atomic_csv(args.output_dir/"peak_coverage.csv", all_coverage)
    all_labels = pd.concat(labels, ignore_index=True)
    atomic_csv(args.output_dir/"event_labels.csv", all_labels)
    atomic_csv(args.output_dir/"event_coverage_summary.csv", all_labels.groupby(["scenario", "variant", "target_status", "snow_status"], dropna=False).size().rename("n_rain_events").reset_index())
    atomic_json(args.output_dir/"analysis_audit.json", dict(n_basins=len(ids), n_jobs=len(jobs), n_original_peaks=len(events),
        n_peak_coverage_rows=len(all_coverage), n_test_event_variant_rows=len(all_labels), cached_jobs=cached,
        elapsed_seconds_before_plotting=time.perf_counter()-started, no_Q_training=True, no_SHAP_recalculation=True,
        no_event_sampling=True, state_time="one day before rainfall starts", no_original_results_overwritten=True))
    from workflow.plot_rain_runoff_probe import summarize
    summarize(args.output_dir)
    for name in ("PROTOCOL.md", "FIGURE_CONTRACT.md"):
        (args.output_dir/name).write_bytes((STAGE/name).read_bytes())
    archive = args.output_dir.with_name(args.output_dir.name+"_return.zip")
    files = [p for p in args.output_dir.iterdir() if p.is_file()]
    files += list((args.output_dir/"figures").glob("*"))
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for path in files:
            zipped.write(path, path.relative_to(args.output_dir))
    print(f"[RETURN THIS] {archive} ({archive.stat().st_size/2**20:.1f} MiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
