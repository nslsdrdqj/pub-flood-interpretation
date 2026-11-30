"""Fixed370 x two directions: held-out Regional encoder, unchanged probe targets."""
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

from workflow.aligned_probe_core import TargetFactory, fit_aligned_task, read_caravan
from workflow.attribute_flood_peaks import _inverse_dynamic, _prediction_tolerance_mm_day
from workflow.experiment_splits import get_temporal_split
from workflow.hydrologic_response_core import caravan_index
from workflow.lstm_baseline import StandardRainfallRunoffLSTM
from workflow.lstm_training import load_final_model
from workflow.paired_attribution_core import atomic_csv, atomic_json, fingerprint, sha256
from workflow.run_aligned_physical_probe import feature_sets, validate_physical_cache
from workflow.run_rain_runoff_probe import fit_job as fit_events, state_table
from workflow.run_state_probe_demo import clean, save_npz
from workflow.run_state_probe_three_targets import (METHODS, load_events, prediction_frame,
    rescore, validate_config, verify_files)
from workflow.standardize_lstm_data import FoldDataProcessor, read_basin_frame
from workflow.rain_runoff_probe_core import daily_frame
from workflow.state_probe_core import SEEDS, baseline_features, endpoint_table, extract_states
from workflow.unseen_probe_core import (assert_matching_endpoint_tables, map_states, union_positions,
    unseen_path, validate_unseen, verify_baselines)

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "outputs/state_probing"
SCENARIOS = ("early_to_late", "late_to_early")
TARGETS = ("swe_loss_15d", "antecedent_wetness")
STATE_FILES = ["endpoints.csv", "rain_events.csv", "grid_states.npz", "rain_states.npz", "state_qa.json"]
SCORE_FILES = ["physical_metrics.csv", "event_metrics.csv", "physical_coverage.csv", "event_coverage.csv",
    "physical_predictions.csv", "event_predictions.csv", "event_labels.csv", "readouts.json", "cv.csv", "support.csv"]
USED = {"source_dir": ["states.npz", "endpoints.csv", "extraction.json"],
        "physical_source": ["metrics.csv", "target_values.csv"],
        "event_source": ["states.npz", "events.csv", "metrics.csv", "labels.csv"]}
NEW_FILES = ["workflow/run_unseen_mechanism_probe.py", "workflow/unseen_probe_core.py", "workflow/plot_unseen_mechanism_probe.py"]


def read(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def source_job(args, name, scenario, basin):
    return getattr(args, name) / "basins" / scenario / basin


def source_signature(args, scenario, basin):
    return {name: sha256(source_job(args, name, scenario, basin) / "complete.json") for name in USED}


def complete(directory, marker_name, stamp, source_hash, files):
    path = directory / marker_name
    if not path.exists():
        return False
    marker = json.loads(path.read_text(encoding="utf-8"))
    if marker["config_hash"] != stamp or marker["source_hash"] != source_hash:
        raise ValueError("Changed unseen cache definition/source; choose a NEW output directory")
    verify_files(directory, marker, files)
    return True


def record_complete(directory, marker, stamp, source_hash, files, **extra):
    atomic_json(directory / marker, dict(config_hash=stamp, source_hash=source_hash,
        files={name: sha256(directory / name) for name in files}, **extra))


def audit(args):
    configs = {name: json.loads((getattr(args, name) / "run_config.json").read_text(encoding="utf-8")) for name in USED}
    original = configs["source_dir"]
    validate_config(original, ROOT)
    protocol = original["protocol"]
    for name in ("physical_source", "event_source"):
        config = configs[name]
        if config.get("synthetic") or fingerprint(config["protocol"]) != config["config_hash"]:
            raise ValueError("Invalid original source configuration: " + name)
        if config["protocol"]["source_config_hash"] != original["config_hash"] or config["protocol"]["smoke_basins"]:
            raise ValueError("Need full-cohort physical/event sources from the SAME original state run")
        for source, expected in config["protocol"]["sources"].items():
            if sha256(ROOT / source) != expected:
                raise ValueError("Frozen source changed: " + source + "; do not overwrite original scientific code")
    events = load_events(args.source_dir, protocol, ROOT)
    for name in ("physical_source", "event_source"):
        other = read(getattr(args, name) / "selected_events.csv", dtype={"basin_id": str}).set_index("event_id").new_class.sort_index()
        pd.testing.assert_series_equal(events.set_index("event_id").new_class.sort_index(), other)
    ids = sorted(protocol["selected_basins"])
    if args.smoke_basins:
        ids = ids[:args.smoke_basins]
        events = events[events.basin_id.isin(ids)].copy()
    physical = caravan_index(args.caravan_dir, set(ids))
    processors = {s: FoldDataProcessor(ROOT / "sourceData", ROOT / "folds.csv", ROOT / "scalers", get_temporal_split(s)) for s in SCENARIOS}
    if sha256(ROOT / "folds.csv") != protocol["inputs"]["folds"]:
        raise ValueError("Original folds changed")
    rows, metadata_cache, replays, inputs = [], {}, {}, {}
    jobs = [(s, b) for b in ids for s in SCENARIOS]
    for scenario, basin in tqdm(jobs, desc="Audit unseen models/caches", unit="job", dynamic_ncols=True):
        try:
            p = processors[scenario]
            fold = int(p.fold_by_basin[basin])
            scaler = p.scaler(fold)
            for name, files in USED.items():
                directory = source_job(args, name, scenario, basin)
                marker = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
                if marker["config_hash"] != configs[name]["config_hash"]:
                    raise ValueError("Original job config differs: " + name)
                verify_files(directory, marker, files)
            skey = f"{scenario}/fold_{fold:02d}"
            path = unseen_path(ROOT, scenario, fold)
            key = (scenario, fold)
            if key not in metadata_cache:
                expected = protocol["inputs"]["weights"][f"{scenario}/regional/fold_{fold:02d}"]
                if sha256(path) != expected or sha256(p.scaler_path(fold)) != protocol["inputs"]["scalers"][skey]:
                    raise ValueError("Original checkpoint/scaler changed")
                if sha256(p.scaler_path(fold).parent / scaler.eligibility_file) != protocol["inputs"]["eligibility"][skey]:
                    raise ValueError("Original eligibility file changed")
                network, checkpoint = load_final_model(path, torch.device("cpu"))
                metadata_cache[key] = {k: checkpoint[k] for k in ("epoch", "model_config", "run_metadata", "scaler_reference")}
                del network, checkpoint
                saved_path = path.parent / "test_predictions.csv"
                saved = read(saved_path, dtype={"basin_id": str}, usecols=["basin_id", "date", "Q_simulated_mm_day"])
                if saved.duplicated(["basin_id", "date"]).any():
                    raise ValueError("Duplicate original unseen Test predictions")
                split = get_temporal_split(scenario)
                if not pd.to_datetime(saved.date).between(split.test.start, split.test.end).all():
                    raise ValueError("Original unseen prediction file contains non-Test dates")
                for target, part in saved[saved.basin_id.isin(ids)].groupby("basin_id"):
                    part = part.sort_values("date")
                    if len(part) < 3 or not np.isfinite(part.Q_simulated_mm_day).all():
                        raise ValueError("Need >=3 original unseen Q predictions for replay")
                    replays[(scenario, target)] = part.iloc[[0, len(part)//2, -1]].to_dict("records")
                inputs[f"{scenario}/fold_{fold:02d}"] = dict(checkpoint=expected,
                    scaler=sha256(p.scaler_path(fold)), predictions=sha256(saved_path))
            check = validate_unseen(metadata_cache[key], scenario, basin, fold, scaler)
            if (scenario, basin) not in replays:
                raise ValueError("No original held-out Test predictions for target basin")
            if sha256(p.basin_files[basin]) != protocol["inputs"]["data"][basin] or sha256(physical[basin]) != protocol["inputs"]["physical"][basin]:
                raise ValueError("Original CAMELS/Caravan file changed")
            rows.append(dict(scenario=scenario, basin_id=basin, target_fold=fold, regional_fold=fold,
                status="ok", scope="regional-unseen", detail=check["eligibility"]["status"]))
        except (OSError, KeyError, ValueError, RuntimeError, TypeError, AssertionError) as error:
            rows.append(dict(scenario=scenario, basin_id=basin, status="failed", detail=str(error)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(args.output_dir / "model_audit.csv", pd.DataFrame(rows))
    if any(row["status"] != "ok" for row in rows):
        raise ValueError("Audit failed; inspect model_audit.csv. No extraction/fitting or runoff training started.")
    settings = dict(version="heldout-encoder-mechanism-v1", regional_scope="regional-unseen",
        selected_basins=ids, scenarios=list(SCENARIOS), smoke_basins=args.smoke_basins,
        original_configs={k: v["config_hash"] for k, v in configs.items()},
        source_config_files={k: sha256(getattr(args, k) / "run_config.json") for k in USED},
        original_inputs=protocol["inputs"], unseen_inputs=inputs,
        source_markers={f"{s}/{b}": source_signature(args, s, b) for s, b in jobs},
        sources={name: sha256(ROOT / name) for name in NEW_FILES}, random_seeds=list(SEEDS),
        physical_swe_unit=protocol["physical_swe_unit"], device=args.device,
        batch_size=args.batch_size, cpu_threads=args.cpu_threads,
        software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__),
        claim="LSTM spatially held out; per-basin probes still fit on target-basin Train labels, not zero-shot probes")
    stamp = fingerprint(settings)
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text())["config_hash"] != stamp:
        raise ValueError("Options/input/code changed; use a NEW output directory")
    atomic_json(config_path, dict(config_hash=stamp, protocol=settings, synthetic=False))
    atomic_csv(args.output_dir / "selected_events.csv", events)
    return jobs, events, processors, physical, stamp, settings, replays


def extract_cache(args, scenario, basin, processor, catalog, replay, directory, stamp, source_hash):
    if complete(directory, "state_complete.json", stamp, source_hash, STATE_FILES):
        return load_cache(directory)
    old = source_job(args, "source_dir", scenario, basin)
    event_old = source_job(args, "event_source", scenario, basin)
    grid = read(old / "endpoints.csv", parse_dates=["date", "window_start_date"])
    grid["event_id"] = grid.event_id.fillna("")
    rain = read(event_old / "events.csv", parse_dates=["rain_start", "rain_end", "pre_date", "next_start", "window_start_date"])
    meta = json.loads((old / "extraction.json").read_text(encoding="utf-8"))
    with np.load(old / "states.npz", allow_pickle=False) as cache:
        grid_values = {k: cache[k] for k in cache.files if k == "B" or k.startswith(("local_", "physical_"))}
        old_windows, old_valid = cache["input_date_days"], cache["valid_table_rows"]
    with np.load(event_old / "states.npz", allow_pickle=False) as cache:
        rain_values = {k: cache[k] for k in cache.files if k == "Bpre" or k.startswith("local_")}
    fold, device = int(processor.fold_by_basin[basin]), torch.device(args.device)
    scaler = processor.scaler(fold)
    path = unseen_path(ROOT, scenario, fold)
    model, checkpoint = load_final_model(path, device)
    check = validate_unseen(checkpoint, scenario, basin, fold, scaler)
    if model.config.hidden_size != grid_values["local_trained"].shape[1]:
        raise ValueError("Unseen/Local capacities differ")
    prepared = processor._prepare(basin, fold, include_static=True)
    expected = endpoint_table(prepared.dates, catalog, processor.temporal_split)
    assert_matching_endpoint_tables(grid[expected.columns], expected, ("date", "window_start_date"))
    expected_rain = state_table(rain, prepared.dates, processor.temporal_split)
    columns = ["position", "window_start_date", "state_status", "split"]
    assert_matching_endpoint_tables(rain[columns], expected_rain[columns], ("window_start_date",))
    good_g, good_r = grid.status.eq("ok").to_numpy(), rain.state_status.eq("ok").to_numpy()
    gp, rp = grid.loc[good_g, "position"].to_numpy(int), rain.loc[good_r, "position"].to_numpy(int)
    dates = pd.DatetimeIndex(prepared.dates)
    raw = _inverse_dynamic(prepared, scaler, prepared.dynamic)
    np.testing.assert_array_equal(old_valid, np.flatnonzero(good_g))
    np.testing.assert_array_equal(old_windows, np.stack([prepared.dates[p-364:p+1].astype("datetime64[D]").astype(np.int64) for p in gp]))
    for values, key, positions, valid, table, date_key in [
        (grid_values, "B", gp, good_g, grid, "date"), (rain_values, "Bpre", rp, good_r, rain, "pre_date")]:
        np.testing.assert_allclose(values[key][valid], baseline_features(raw, positions, table.loc[valid, date_key]), rtol=2e-5, atol=2e-5)
    replay_positions = dates.get_indexer(pd.to_datetime([r["date"] for r in replay]))
    union = union_positions(gp, rp, replay_positions)
    replay_qa = []
    for version in ("trained", *[f"random_{seed}" for seed in SEEDS]):
        # Random encoders share the trained model's architecture and input windows.
        if version == "trained":
            network = model
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(version.split("_")[-1]))
                network = StandardRainfallRunoffLSTM(model.config).to(device).eval()
        with tqdm(total=len(union), desc=f"{basin} unseen {version}", unit="window", leave=False, dynamic_ncols=True) as bar:
            c, _, q = extract_states(network, prepared.dynamic, prepared.static, union, device, args.batch_size, bar)
        grid_values["regional_" + version] = map_states(union, c, gp, good_g, len(grid))
        rain_values["regional_" + version] = map_states(union, c, rp, good_r, len(rain))
        if version == "trained":
            q_mm = scaler.inverse_target(q)
            rain_values["regional_Qpre"] = np.full(len(rain), np.nan)
            rain_values["regional_Qpre"][good_r] = q_mm[np.searchsorted(union, rp)]
            for position, record in zip(replay_positions, replay):
                prediction = float(q_mm[np.searchsorted(union, position)])
                truth = float(record["Q_simulated_mm_day"])
                if not np.isfinite([prediction, truth]).all():
                    raise ValueError("Non-finite unseen Q replay")
                error, tolerance = abs(prediction-truth), _prediction_tolerance_mm_day(prediction, truth)
                if error > tolerance:
                    raise ValueError(f"Original unseen Q replay failed: {basin}/{record['date']}")
                replay_qa.append(dict(date=record["date"], error_mm_day=error, tolerance_mm_day=tolerance))
        if network is not model:
            del network
    del model, checkpoint
    atomic_csv(directory / "endpoints.csv", grid)
    atomic_csv(directory / "rain_events.csv", rain)
    save_npz(directory / "grid_states.npz", **grid_values)
    save_npz(directory / "rain_states.npz", **rain_values)
    meta.update(regional_fold=fold, regional_scope="regional-unseen", unseen_validation=check,
        unseen_Q_replay=replay_qa, n_union_windows=len(union), seen_regional_states_reused=False,
        local_state_vectors_reused=True, no_runoff_model_training=True)
    atomic_json(directory / "state_qa.json", clean(meta))
    record_complete(directory, "state_complete.json", stamp, source_hash, STATE_FILES)
    return grid, grid_values, rain, rain_values, meta


def load_cache(directory):
    grid = read(directory / "endpoints.csv", parse_dates=["date", "window_start_date"])
    grid["event_id"] = grid.event_id.fillna("")
    rain = read(directory / "rain_events.csv", parse_dates=["rain_start", "rain_end", "pre_date", "next_start", "window_start_date"])
    values = []
    for name in ("grid_states.npz", "rain_states.npz"):
        with np.load(directory / name, allow_pickle=False) as cache:
            values.append({k: cache[k] for k in cache.files})
    return grid, values[0], rain, values[1], json.loads((directory / "state_qa.json").read_text(encoding="utf-8"))


def fit_physical(table, values, meta, daily, catalog, scenario, basin, previous):
    split, frames, models, support_rows, cv_rows = get_temporal_split(scenario), [], {}, [], []
    validate_physical_cache(daily, values)
    # The streamflow encoder is held out spatially. Readouts still use the
    # target basin's physical series from the training period.
    factory = TargetFactory(daily, split.train.start)
    reference = read(previous / "target_values.csv", parse_dates=["date"]).set_index("date")
    for target in TARGETS:
        current = factory.series(target, split.train.end).reindex(reference.index)
        np.testing.assert_allclose(current, reference[target], rtol=1e-10, atol=1e-12, equal_nan=True)
        for role in ("regional", "local"):
            if target != "swe_loss_15d" or meta["swe_support_train_only"]["eligible"]:
                y, pred, cv, fits, support = fit_aligned_task(table, feature_sets(values, role), factory,
                    target, split.train.start, split.train.end)
            else:
                y, cv, support = np.full(len(table), np.nan), [], []
                pred = {name: np.full(len(table), np.nan) for name in METHODS}
                fits = {name: {"status": "not_snow_informative_in_Train"} for name in METHODS if name != "Seasonal"}
            frames.append(prediction_frame(table, target, role, y, pred))
            models[f"{target}/{role}/anomaly"] = fits
            support_rows.extend([dict(r, target=target, role=role) for r in support])
            cv_rows.extend([dict(r, target=target, role=role) for r in cv])
    predictions = pd.concat(frames, ignore_index=True)
    scored, coverage = rescore(predictions, models, catalog, basin, scenario)
    return scored, coverage, predictions, models, pd.DataFrame(support_rows), pd.DataFrame(cv_rows)


def retain_local(new, previous, keys):
    old = previous[previous.role.eq("local")].copy()
    current = new[new.role.eq("local")].set_index(keys).sort_index()
    expected = old.set_index(keys).sort_index()
    pd.testing.assert_index_equal(current.index, expected.index)
    for field in ("n", "mse", "gain_vs_B"):
        np.testing.assert_allclose(current[field], expected[field], rtol=1e-8, atol=1e-10, equal_nan=True)
    result = pd.concat([new[new.role.eq("regional")], old], ignore_index=True)
    base_keys = [k for k in keys if k != "readout"]
    verify_baselines(result[result.role.eq("regional")], result[result.role.eq("local")], base_keys)
    result["regional_scope"] = "regional-unseen"
    return result


def run_job(args, scenario, basin, processor, physical, catalog, replay, directory, stamp, signature):
    grid, gv, rain, rv, meta = extract_cache(args, scenario, basin, processor, catalog, replay, directory, stamp, signature)
    daily, physical_qa = read_caravan(physical, args.swe_unit)
    old_phys = source_job(args, "physical_source", scenario, basin)
    pm, pc, pp, models_p, support_p, cv_p = fit_physical(grid, gv, meta, daily, catalog, scenario, basin, old_phys)
    old_pm = read(old_phys / "metrics.csv", dtype={"basin_id": str})
    old_pm = old_pm[old_pm.target.isin(TARGETS)]
    pm = retain_local(pm, old_pm, ["target", "population", "event_class", "readout"])
    scaler = processor.scaler(int(processor.fold_by_basin[basin]))
    raw = read_basin_frame(processor.basin_files[basin], scaler.source_columns)
    from workflow.hydrologic_response_core import SWE
    outputs, models_e = fit_events(rain, rv, daily_frame(raw), daily[SWE], catalog, scenario, basin)
    old_event = source_job(args, "event_source", scenario, basin)
    outputs["metrics.csv"] = retain_local(outputs["metrics.csv"], read(old_event / "metrics.csv", dtype={"basin_id": str}),
        ["variant", "population", "readout"])
    labels = outputs["labels.csv"]
    old_labels = read(old_event / "labels.csv", dtype={"basin_id": str})
    label_keys = ["variant", "storm_id"]
    check_columns = ["coefficient", "target_status", "snow_status", "state_status"]
    a, b = labels.set_index(label_keys)[check_columns].sort_index(), old_labels.set_index(label_keys)[check_columns].sort_index()
    pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=1e-10, atol=1e-12)
    for name, frame in [("physical_metrics", pm), ("physical_coverage", pc), ("physical_predictions", pp),
        ("event_metrics", outputs["metrics.csv"]), ("event_coverage", outputs["peak_coverage.csv"]),
        ("event_predictions", outputs["predictions.csv"]), ("event_labels", labels),
        ("support", pd.concat([support_p.assign(task_family="physical"), outputs["support.csv"].assign(task_family="event")], ignore_index=True)),
        ("cv", pd.concat([cv_p.assign(task_family="physical"), outputs["cv.csv"].assign(task_family="event")], ignore_index=True))]:
        atomic_csv(directory / (name + ".csv"), frame)
    atomic_json(directory / "readouts.json", clean(dict(physical=models_p, event=models_e, physical_qa=physical_qa)))


def summarize(args):
    config = json.loads((args.output_dir / "run_config.json").read_text(encoding="utf-8"))
    stamp, settings = config["config_hash"], config["protocol"]
    physical, event, coverage, physical_coverage, timing, qa_rows = [], [], [], [], [], []
    for basin in settings["selected_basins"]:
        for scenario in SCENARIOS:
            directory = args.output_dir / "basins" / scenario / basin
            signature = fingerprint(settings["source_markers"][f"{scenario}/{basin}"])
            if not complete(directory, "complete.json", stamp, signature, STATE_FILES + SCORE_FILES + ["state_complete.json"]):
                raise ValueError(f"Incomplete unseen job: {scenario}/{basin}; no partial formal summary")
            physical.append(read(directory / "physical_metrics.csv", dtype={"basin_id": str}))
            physical_coverage.append(read(directory / "physical_coverage.csv", dtype={"basin_id": str}))
            event.append(read(directory / "event_metrics.csv", dtype={"basin_id": str}))
            coverage.append(read(directory / "event_coverage.csv", dtype={"basin_id": str}))
            state = json.loads((directory / "state_qa.json").read_text())
            qa_rows.append(dict(scenario=scenario, basin_id=basin, regional_fold=state["regional_fold"],
                held_out=state["unseen_validation"]["target_absent_from_training"],
                max_Q_replay_error=max(r["error_mm_day"] for r in state["unseen_Q_replay"]),
                n_union_windows=state["n_union_windows"], local_states_reused=True))
            timing.append(json.loads((directory / "complete.json").read_text())["timing"])
    atomic_csv(args.output_dir / "physical_metrics.csv", pd.concat(physical, ignore_index=True))
    atomic_csv(args.output_dir / "event_metrics.csv", pd.concat(event, ignore_index=True))
    atomic_csv(args.output_dir / "physical_coverage.csv", pd.concat(physical_coverage, ignore_index=True))
    atomic_csv(args.output_dir / "peak_coverage.csv", pd.concat(coverage, ignore_index=True))
    atomic_csv(args.output_dir / "state_audit.csv", pd.DataFrame(qa_rows))
    atomic_csv(args.output_dir / "timing.csv", pd.DataFrame(timing))
    from workflow.plot_unseen_mechanism_probe import plot_results
    plot_results(args.output_dir)
    for name in ("PROTOCOL.md", "CAPTIONS.md"):
        (args.output_dir / name).write_bytes((STAGE / name).read_bytes())
    if settings["smoke_basins"]:
        seconds = float(pd.DataFrame(timing).elapsed_seconds.mean())
        print(f"[SMOKE TIMING] {seconds:.1f} s/job; rough 740-job extrapolation: {740*seconds/3600:.1f} h. "
              "Excludes audit/packing and basin heterogeneity; NOT a completion-time guarantee.", flush=True)
    archive = args.output_dir.with_name(args.output_dir.name + "_return.zip")
    files = [p for p in args.output_dir.iterdir() if p.is_file()]
    files += [p for p in (args.output_dir / "figures").iterdir() if p.is_file()]
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for path in files:
            zipped.write(path, path.relative_to(args.output_dir))
    print(f"[RETURN THIS] {archive} ({archive.stat().st_size/2**20:.1f} MiB)", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "outputs/state_probing/outputs_all370_both")
    parser.add_argument("--physical-source", type=Path, default=ROOT / "outputs/state_probing/outputs_aligned370_both")
    parser.add_argument("--event-source", type=Path, default=ROOT / "outputs/state_probing/outputs_event_response370_both")
    parser.add_argument("--caravan-dir", type=Path, default=ROOT / "data/caravan")
    parser.add_argument("--output-dir", type=Path, default=STAGE / "outputs_unseen370_both")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--smoke-basins", type=int, default=0)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.cpu_threads < 1 or not 0 <= args.smoke_basins <= 370:
        parser.error("Need positive batch/threads and smoke count 0..370")
    for name in (*USED, "caravan_dir", "output_dir"):
        setattr(args, name, getattr(args, name).resolve())
    if args.smoke_basins:
        args.output_dir = args.output_dir.with_name(args.output_dir.name + f"_smoke{args.smoke_basins}")
    protected = [ROOT / "runs", ROOT / "scalers", ROOT / "sourceData", *[getattr(args, k) for k in USED]]
    if args.output_dir == ROOT or any(p == args.output_dir or p in args.output_dir.parents or args.output_dir in p.parents for p in protected):
        raise ValueError("Use a NEW independent output directory")
    required = [getattr(args, k) / "run_config.json" for k in USED] + [ROOT / "runs", ROOT / "sourceData", ROOT / "scalers", ROOT / "folds.csv", args.caravan_dir]
    missing = [str(p) for p in required if not p.exists()]
    if missing and not args.summarize_only:
        raise FileNotFoundError("Run on the computation computer; missing required inputs:\n" + "\n".join(missing))
    if (args.output_dir.exists() and any(p.name != "model_audit.csv" for p in args.output_dir.iterdir())
            and not (args.output_dir / "run_config.json").exists()):
        raise ValueError("Nonempty unrelated output folder; choose a NEW output directory")
    if args.summarize_only:
        summarize(args)
        return 0
    torch.set_num_threads(args.cpu_threads)
    with threadpool_limits(limits=args.cpu_threads):
        jobs, events, processors, physical, stamp, settings, replays = audit(args)
        if args.audit_only:
            print("Unseen audit passed. No state extraction, probe fitting or runoff training started.")
            return 0
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; no silent CPU fallback")
        args.swe_unit = settings["physical_swe_unit"]
        measured, cached = [], 0
        with tqdm(total=len(jobs), desc="Unseen mechanism total", unit="basin-direction", dynamic_ncols=True) as progress:
            for scenario, basin in jobs:
                directory = args.output_dir / "basins" / scenario / basin
                signature = fingerprint(source_signature(args, scenario, basin))
                if complete(directory, "complete.json", stamp, signature, STATE_FILES + SCORE_FILES + ["state_complete.json"]):
                    cached += 1
                else:
                    started = time.perf_counter()
                    processor = processors[scenario]
                    fold = int(processor.fold_by_basin[basin])
                    live = settings["unseen_inputs"][f"{scenario}/fold_{fold:02d}"]
                    if sha256(unseen_path(ROOT, scenario, fold)) != live["checkpoint"] or sha256(processor.scaler_path(fold)) != live["scaler"]:
                        raise ValueError("Unseen checkpoint/scaler changed after audit")
                    for name, files in USED.items():
                        src = source_job(args, name, scenario, basin)
                        verify_files(src, json.loads((src / "complete.json").read_text(encoding="utf-8")), files)
                    own = events[events.scenario.eq(scenario) & events.basin_id.eq(basin)]
                    run_job(args, scenario, basin, processors[scenario], physical[basin], own,
                        replays[(scenario, basin)], directory, stamp, signature)
                    if source_signature(args, scenario, basin) != settings["source_markers"][f"{scenario}/{basin}"]:
                        raise ValueError("Original source changed during job")
                    refs = settings["original_inputs"]
                    if sha256(processor.basin_files[basin]) != refs["data"][basin] or sha256(physical[basin]) != refs["physical"][basin]:
                        raise ValueError("CAMELS/Caravan changed during job")
                    measured.append(time.perf_counter()-started)
                    record_complete(directory, "complete.json", stamp, signature,
                        STATE_FILES + SCORE_FILES + ["state_complete.json"],
                        timing=dict(scenario=scenario, basin_id=basin, elapsed_seconds=measured[-1]))
                progress.update()
                eta = np.mean(measured) * (len(jobs)-progress.n) / 60 if measured else np.nan
                progress.set_postfix(basin=basin, direction=scenario, cached=cached, new=len(measured), measured_ETA_min=f"{eta:.1f}")
        summarize(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
