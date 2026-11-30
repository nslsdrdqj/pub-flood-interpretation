"""Refit physical-target Ridge probes using completed, immutable LSTM states.

No runoff-model calls, GPU work, state extraction or replacement of old results.
All targets come from the same Caravan files as the original physical analysis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from workflow.aligned_probe_core import (CLASS_FOR, LABELS, PRECIP, SOIL, SWE, TARGETS,
                                TargetFactory, fit_aligned_task, read_caravan)
from workflow.experiment_splits import get_temporal_split
from workflow.hydrologic_response_core import caravan_index
from workflow.paired_attribution_core import atomic_csv, atomic_json, fingerprint, sha256
from workflow.plot_state_probe_results import configure as configure_base, describe, draw_group, limits
from workflow.run_state_probe_three_targets import (CLASSES, COLORS, KEYS, METHODS, ROLES,
    SCENARIOS, clean, load_events, prediction_frame, rescore, validate_config, verify_files)
from workflow.state_probe_core import SEEDS

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "outputs/state_probing"
SOURCE_FILES = ["states.npz", "endpoints.csv", "extraction.json", "predictions.csv", "readouts.json", "metrics.csv"]
JOB_FILES = ["metrics.csv", "class_coverage.csv", "predictions.csv", "readouts.json", "support.csv",
             "cv.csv", "physical_qa.json", "target_support.csv", "target_values.csv"]
DEFINITIONS = {
    "swe_loss_15d": {"display": "Cumulative SWE loss", "unit": "mm", "log_transform": False,
        "window": "15 calendar dates t-14 through t, including peak day; 14 internal SWE differences",
        "formula": "sum(max(SWE[i-1]-SWE[i],0) * (Caravan_daily_mean_T[i]>0 degC))",
        "quality": "joint P/T/SWE coverage >=90%; finite SWE pairs >=12/14; no gap bridging",
        "interpretation": "snow-loss proxy, NOT measured snowmelt or meltwater discharge"},
    "precip_caravan_day": {"display": "Daily precipitation", "unit": "mm/day",
        "field": PRECIP, "interpretation": "external daily reference, NOT the exact CAMELS input-memory target"},
    "antecedent_wetness": {"display": "Antecedent soil wetness", "unit": "percentile fraction [0,1]",
        "formula": "max(monthly percentile of prior-7-day surface mean, monthly percentile of prior-7-day 0-1m mean)",
        "soil_depths_cm": [[0, 7], [7, 28], [28, 100]], "root_zone_weights": [.07, .21, .72],
        "window": "t-7 through t-1; all 7 days valid in each component",
        "percentile_reference": "within basin/month and each CV fit block; full Train only for final test evaluation",
        "difference_from_old_physical_figure": "old descriptive plot ranked the full available record"},
    "common": {"source": "unchanged original Caravan basin CSVs, SHA256 verified",
        "tasks": "31-day-smoothed Train-climatology anomalies, same CV/purge/readouts as original",
        "baseline": "B is still the original CAMELS model-input P/T aggregates and DOY harmonics",
        "short_SWE_label": "only the label omits warm-day wording; T>0 filtering IS retained",
        "event_catalog": "original 370 basins, both directions, all 46440 events; labels NOT recomputed",
        "snow_eligibility": "retain original Train-only >=10 SWE>=1mm days in >=3 water years",
        "boundary": "Train-derived targets cannot use pre-Train physical days",
        "causal_limit": "decodability is not causal use or physical water-balance verification"}}


def configure():
    configure_base()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})


def feature_sets(values, role):
    state = values[role+"_trained"]
    features = {"B": values["B"], "c": state, "B+c": np.column_stack([values["B"], state])}
    features.update({f"B+random_{seed}": np.column_stack([values["B"], values[f"{role}_random_{seed}"]])
                     for seed in SEEDS})
    return features


def validate_physical_cache(daily, values):
    """Confirm the raw SWE/root-zone values still match the original extraction."""
    dates = pd.to_datetime(values["physical_date_days"], unit="D")
    for actual, saved in [(np.log1p(daily[SWE].reindex(dates).to_numpy(float)), values["physical_swe_log"]),
                          (daily.soil_0_1m.reindex(dates).to_numpy(float), values["physical_soil"])]:
        if not np.allclose(actual, saved, rtol=1e-10, atol=1e-10, equal_nan=True):
            raise ValueError("Caravan SWE/soil no longer match the original physical cache")


def fit_job(table, values, meta, daily, events, basin, scenario):
    split = get_temporal_split(scenario)
    factory = TargetFactory(daily, split.train.start)
    frames, models, supports, cvs, target_support = [], {}, [], [], []
    final_targets = pd.DataFrame({target: factory.series(target, split.train.end) for target in TARGETS})
    for target in TARGETS:
        series = final_targets[target]
        train = series.loc[split.train.start:split.train.end].dropna()
        test = series.loc[split.test.start:split.test.end].dropna()
        snow_eligible = target != "swe_loss_15d" or bool(meta["swe_support_train_only"]["eligible"])
        target_support.append({"scenario": scenario, "basin_id": basin, "target": target,
            "n_valid_train_days": len(train), "n_valid_test_days": len(test),
            "n_nonzero_train_days": int(train.ne(0).sum()),
            "train_variance": float(train.var(ddof=0)) if len(train) else np.nan,
            "original_snow_eligible": snow_eligible})
        for role in ROLES:
            if snow_eligible:
                y, pred, cv, fits, support = fit_aligned_task(table, feature_sets(values, role), factory,
                                                            target, split.train.start, split.train.end)
            else:
                y = np.full(len(table), np.nan)
                pred = {name: np.full(len(table), np.nan) for name in METHODS}
                fits = {name: {"status": "not_snow_informative_in_Train"} for name in METHODS if name != "Seasonal"}
                cv, support = [], [{"status": "not_snow_informative_in_Train"}]
            frames.append(prediction_frame(table, target, role, y, pred))
            models[f"{target}/{role}/anomaly"] = fits
            supports.extend([dict(row, target=target, role=role) for row in support])
            cvs.extend([dict(row, target=target, role=role) for row in cv])
    predictions = pd.concat(frames, ignore_index=True)
    metrics, coverage = rescore(predictions, models, events, basin, scenario)
    return metrics, coverage, predictions, models, pd.DataFrame(supports), pd.DataFrame(cvs), pd.DataFrame(target_support), final_targets


def derived_tables(metrics, ids, scenarios):
    if metrics.duplicated(KEYS+["readout"]).any():
        raise ValueError("Duplicate aligned score keys")
    wide = metrics.pivot(index=KEYS, columns="readout", values="gain_vs_B").reindex(columns=METHODS)
    index = pd.MultiIndex.from_tuples([(s, b, t, r, p, c) for s in scenarios for b in ids
        for t in TARGETS for r in ROLES for p, c in [("grid", 0), ("peaks", 0), ("peaks", 1), ("peaks", 2), ("peaks", 3)]], names=KEYS)
    wide = wide.reindex(index)
    names = [f"B+random_{seed}" for seed in SEEDS]
    random = wide[names].median(axis=1).where(wide[names].notna().all(axis=1))
    values = {"Trained": wide["B+c"], "Random": random, "Mismatch": wide["B+c_mismatched"]}
    distribution = pd.concat([v.rename("value").reset_index().assign(method=k) for k, v in values.items()], ignore_index=True)
    controls = pd.concat([(values["Trained"]-values[k]).rename("value").reset_index().assign(
        comparison=f"Trained minus {k.lower()}") for k in ("Random", "Mismatch")], ignore_index=True)
    roles = values["Trained"].unstack("role")
    differences = (roles.regional-roles.local).rename("value").reset_index()
    differences["comparison"] = "Regional-seen minus Local"
    return distribution, controls, differences


def make_figure(frame, scenario, kind="gain", view="all", symlog=True):
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 472.08/72), squeeze=False)
    fig.subplots_adjust(left=.12, right=.985, bottom=.105, top=.905, hspace=.80, wspace=.40)
    for i, target in enumerate(TARGETS):
        for j, population in enumerate(("grid", "peaks")):
            ax = axes[i, j]
            event_class = CLASS_FOR[target] if view == "matched" and population == "peaks" else 0
            part = frame[frame.target.eq(target) & frame.scenario.eq(scenario) &
                         frame.population.eq(population) & frame.event_class.eq(event_class)]
            labels = ("Trained", "Random", "Mismatch") if kind == "gain" else ("Trained minus random", "Trained minus mismatch")
            offsets = (-.26, 0, .26) if kind == "gain" else (-.17, .17)
            for x, role in enumerate(ROLES):
                counts = []
                for offset, label in zip(offsets, labels):
                    group = part[part.role.eq(role) & part["method" if kind == "gain" else "comparison"].eq(label)]
                    style = label if kind == "gain" else ("Random" if label.endswith("random") else "Trained")
                    color = COLORS[role] if kind != "gain" or label == "Trained" else COLORS["control"]
                    counts.append(draw_group(ax, group, x*1.25+offset, color, style))
                ax.text(x*1.25, 1.015, "n = "+"/".join(map(str, counts)), transform=ax.get_xaxis_transform(), ha="center", fontsize=7)
            ax.set_xticks([0, 1.25], list(ROLES.values()))
            ax.set_xlim(-.54, 1.79)
            heading = CLASSES[CLASS_FOR[target]] if event_class else LABELS[target]+" · "+("7-day grid" if population == "grid" else "All flood peaks")
            ax.text(-.01, 1.18, f"({'abcdef'[i*2+j]})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
            ax.text(.10, 1.18, heading, transform=ax.transAxes, fontsize=7, va="bottom")
            ax.axhline(0, color="#9299A1", linewidth=.6, linestyle=":", zorder=0)
            limits(ax, part.value, symlog)
            ax.set_ylabel(("MSE reduction, G" if kind == "gain" else "Paired difference in G")+(" (symlog)" if symlog else ""))
            ax.spines["left"].set_color("#737E8A")
            ax.spines["bottom"].set_color("#737E8A")
            ax.tick_params(width=.7, length=3)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E2E7ED", linewidth=.5)
    if kind == "gain":
        handles = [Line2D([], [], marker="o", color="black", linestyle="", label="Trained state"),
            Line2D([], [], marker="o", color=COLORS["control"], markerfacecolor="none", linestyle="", label="Random (3-seed median)"),
            Line2D([], [], marker="x", color=COLORS["control"], linestyle="", label="Cross-year mismatch")]
    else:
        handles = [Line2D([], [], marker="o", color="black", markerfacecolor="none", linestyle="", label="Trained minus random"),
                   Line2D([], [], marker="o", color="black", linestyle="", label="Trained minus mismatch")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.55, .017), ncol=len(handles), fontsize=7)
    return fig


CAPTION = """# Aligned physical-target state probes

Three rows: cumulative SWE loss (mm), daily Caravan precipitation (mm/day),
antecedent soil wetness (monthly percentile fraction). Short SWE labels omit
the word warm; the Tmean>0 degC filter is RETAINED and is not a name-only change
to measured melt. Exact definitions and QC are in definitions.json.

All three targets use the unchanged original Caravan basin CSVs. B and all
trained/random states still use the original CAMELS LSTM input windows. They
are not changed to Caravan forcings. The old exact-input P memory control,
log-SWE stock probe and 0-1m raw-moisture probe are NOT overwritten or relabelled.

SWE: original stage-19 t-14..t window (15 SWE samples, 14 internal differences),
sum positive SWE losses on days with Caravan mean T>0 degC. Missingness follows
the original 90% joint coverage / 80% finite-pair rules. This is not measured
meltwater delivery or a runoff fraction; daily snow storage changes can include
other losses and hide simultaneous snowfall/melt.

Wetness: use prior-7-day means (t-7..t-1) of surface moisture (0-7cm) and
depth-weighted 0-1m moisture, rank within basin/calendar month, take their maximum.
Unlike the historical descriptive plot, reference distributions are fitted on
each CV fit block, then on full Train for final Test transformation. No Test or
future CV values enter these transforms. This deliberate reference-period
difference is necessary and is NOT described as numerical identity to the old
full-record percentile. Initial Train-derived labels cannot borrow pre-Train days.

Same original 365 retained-row states, 7-calendar-day grid, 3 expanding Train-CV
folds, overlapping-input purge, Ridge alphas, 3 random seeds and same-MMDD
cross-year Train-label mismatch. The existing Train snow-informativeness rule
is retained; unsupported fits and target days stay missing, never zero.
Probe fits/climatology/percentiles never use Test outcomes or event classes.

01: main 3x2, LEFT 7-day grid / RIGHT all original flood peaks, separate temporal
directions. 02: supplementary matching-class peaks on right; ALL targets are
also scored in ALL classes and exported. 03: within-basin paired trained-minus-
random/mismatch differences. No event subsampling or new class-event cutoff.

G=1-MSE(readout)/MSE(B), computed on identical finite dates across supported
readouts. Positive means lower error than B. Dots: all finite basin scores;
boxes: medians and IQR; whiskers: 1.5 IQR, not confidence intervals. Random
controls require all 3 seeds. Basins receive equal weight. Class groups with
one event are flagged. All tails retained; symlog linear core is +/-0.1 and
unclipped linear companions are supplied. No new p-values or causal claims.

Original event class labels already used external snow/wetness diagnostics;
larger defining variables in those classes do not independently validate the
classification. Decodability does NOT establish causal use by the Q head.
"""


def summarize(output, ids, metrics, coverage):
    atomic_csv(output/"metrics.csv", metrics)
    atomic_csv(output/"class_coverage.csv", coverage)
    distribution, controls, differences = derived_tables(metrics, ids, list(SCENARIOS))
    tables = [("distribution_source", distribution), ("control_differences_source", controls), ("model_differences_source", differences)]
    parts = []
    for name, frame in tables:
        atomic_csv(output/(name+".csv"), frame)
        groups = ["scenario", "target", "population", "event_class"]
        groups += ["role", "method"] if name == "distribution_source" else (["role", "comparison"] if name.startswith("control") else ["comparison"])
        parts.append(describe(frame, groups).rename(columns={"method": "comparison"}).assign(table=name))
    atomic_csv(output/"summary.csv", pd.concat(parts, ignore_index=True))
    configure()
    figures = output/"figures"
    figures.mkdir(exist_ok=True)
    jobs = [(stem, frame, kind, view, scenario) for scenario in SCENARIOS for stem, frame, kind, view in
            [("01_gain", distribution, "gain", "all"), ("02_class_matched_gain", distribution, "gain", "matched"),
             ("03_control_differences", controls, "controls", "all")]]
    for number, (stem, frame, kind, view, scenario) in enumerate(jobs, 1):
        print(f"[FIGURE {number}/{len(jobs)}] {stem} {scenario}", flush=True)
        for symlog in (True, False):
            fig = make_figure(frame, scenario, kind, view, symlog)
            for suffix in (".png", ".pdf", ".svg"):
                fig.savefig(figures/(stem+"_"+scenario+"_3x2"+("_symlog" if symlog else "_linear_full")+suffix), dpi=600, facecolor="white")
            plt.close(fig)
    (output/"CAPTIONS.md").write_text(CAPTION, encoding="utf-8")
    archive = output.with_name(output.name+"_return.zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zipped:
        for path in sorted(output.iterdir()):
            if path.is_file():
                zipped.write(path, path.name)
        for path in sorted(figures.iterdir()):
            zipped.write(path, "figures/"+path.name)
    print(f"[RETURN THIS] {archive} ({archive.stat().st_size/2**20:.1f} MiB)", flush=True)


def audit_jobs(source, files, protocol, ids, output):
    rows = []
    physical_hashes = {}
    for basin in tqdm(ids, desc="Audit Caravan", unit="basin", dynamic_ncols=True):
        physical_hashes[basin] = sha256(files[basin])
    for basin in tqdm(ids, desc="Audit cached jobs", unit="basin", dynamic_ncols=True):
        for scenario in SCENARIOS:
            try:
                original = source/"basins"/scenario/basin
                marker = json.loads((original/"complete.json").read_text())
                if marker["config_hash"] != fingerprint(protocol):
                    raise ValueError("Original job configuration changed")
                verify_files(original, marker, SOURCE_FILES)
                if physical_hashes[basin] != protocol["inputs"]["physical"][basin]:
                    raise ValueError("Caravan file differs from original physical source")
                status, detail = "ok", ""
            except (OSError, ValueError, KeyError) as error:
                status, detail = "failed", str(error)
            rows.append({"scenario": scenario, "basin_id": basin, "status": status, "detail": detail})
    audit = pd.DataFrame(rows)
    atomic_csv(output/"model_audit.csv", audit)
    if not audit.status.eq("ok").all():
        raise ValueError(f"Audit failed; inspect {output/'model_audit.csv'}. No probes were fitted.")
    return physical_hashes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT/"outputs/state_probing/outputs_all370_both")
    parser.add_argument("--caravan-dir", type=Path, default=ROOT / "data/caravan")
    parser.add_argument("--output-dir", type=Path, default=STAGE/"outputs_aligned370_both")
    parser.add_argument("--smoke-basins", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args(argv)
    source, output = args.source_dir.resolve(), args.output_dir.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Use a separate output directory; original results are read-only")
    if args.cpu_threads < 1 or args.smoke_basins < 0 or args.smoke_basins > 370:
        raise ValueError("Invalid CPU threads or smoke basin count")
    config = json.loads((source/"run_config.json").read_text(encoding="utf-8"))
    validate_config(config, ROOT)
    events = load_events(source, config["protocol"], ROOT)
    ids = list(config["protocol"]["selected_basins"])
    if args.smoke_basins:
        ids = sorted(ids)[:args.smoke_basins]
        events = events[events.basin_id.isin(ids)].copy()
        output = output.with_name(output.name+f"_smoke{args.smoke_basins}")
    files = caravan_index(args.caravan_dir, set(ids))
    if output.exists() and any(output.iterdir()) and not (output/"run_config.json").exists():
        raise ValueError("Nonempty unrelated output directory; select a NEW one")
    dependencies = ["workflow/run_aligned_physical_probe.py", "workflow/aligned_probe_core.py", "workflow/run_state_probe_three_targets.py", "workflow/plot_state_probe_results.py"]
    settings = {"version": "aligned-physical-targets-v1", "source_config_hash": config["config_hash"],
        "source_run_config_sha256": sha256(source/"run_config.json"), "source_events_sha256": sha256(source/"selected_events.csv"),
        "selected_basins": ids, "scenarios": list(SCENARIOS), "smoke_basins": args.smoke_basins,
        "definitions": DEFINITIONS, "sources": {name: sha256(ROOT/name) for name in dependencies}}
    stamp = fingerprint(settings)
    cfgpath = output/"run_config.json"
    if cfgpath.exists() and json.loads(cfgpath.read_text())["config_hash"] != stamp:
        raise ValueError("Definition/code/source changed; use a NEW output directory")
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(cfgpath, {"config_hash": stamp, "protocol": settings, "synthetic": False})
    atomic_json(output/"definitions.json", DEFINITIONS)
    atomic_csv(output/"selected_events.csv", events)
    audit_jobs(source, files, config["protocol"], ids, output)
    if args.audit_only:
        print("Audit passed; no probe fitting or figures were started.", flush=True)
        return 0
    metrics, coverage, supports, timings = [], [], [], []
    jobs = [(scenario, basin) for basin in ids for scenario in SCENARIOS]
    cached = 0
    last_basin, daily, physical_qa = None, None, None
    started = time.perf_counter()
    with threadpool_limits(limits=args.cpu_threads), tqdm(total=len(jobs), desc="Aligned probe total", unit="basin-direction", dynamic_ncols=True) as progress:
        for scenario, basin in jobs:
            before = time.perf_counter()
            original = source/"basins"/scenario/basin
            destination = output/"basins"/scenario/basin
            done = destination/"complete.json"
            source_marker_hash = sha256(original/"complete.json")
            if done.exists():
                marker = json.loads(done.read_text())
                if marker["config_hash"] != stamp or marker["source_marker_sha256"] != source_marker_hash:
                    raise ValueError("Cached result belongs to different sources/options")
                verify_files(destination, marker, JOB_FILES)
                cached += 1
            else:
                table = pd.read_csv(original/"endpoints.csv", parse_dates=["date"], dtype={"event_id": str})
                table["event_id"] = table.event_id.fillna("")
                meta = json.loads((original/"extraction.json").read_text())
                if meta.get("scenario") != scenario or meta["basin_id"] != basin or meta["config_hash"] != config["config_hash"]:
                    raise ValueError("Original extraction metadata differs")
                with np.load(original/"states.npz", allow_pickle=False) as cache:
                    values = {name: cache[name] for name in cache.files}
                if basin != last_basin:
                    if sha256(files[basin]) != config["protocol"]["inputs"]["physical"][basin]:
                        raise ValueError("Caravan source changed after the initial audit")
                    daily, physical_qa = read_caravan(files[basin], config["protocol"]["physical_swe_unit"])
                    last_basin = basin
                validate_physical_cache(daily, values)
                own = events[events.scenario.eq(scenario) & events.basin_id.eq(basin)]
                scored, cover, pred, models, support, cv, target_support, target_values = fit_job(table, values, meta, daily, own, basin, scenario)
                for name, frame in [("metrics", scored), ("class_coverage", cover), ("predictions", pred), ("support", support), ("cv", cv), ("target_support", target_support)]:
                    atomic_csv(destination/(name+".csv"), frame)
                atomic_csv(destination/"target_values.csv", target_values.rename_axis("date").reset_index())
                atomic_json(destination/"readouts.json", clean(models))
                atomic_json(destination/"physical_qa.json", physical_qa)
                if sha256(files[basin]) != config["protocol"]["inputs"]["physical"][basin]:
                    raise ValueError("Caravan source changed during probe fitting; job is not marked complete")
                verify_files(original, json.loads((original/"complete.json").read_text()), SOURCE_FILES)
                atomic_json(done, {"config_hash": stamp, "source_marker_sha256": source_marker_hash,
                    "files": {name: sha256(destination/name) for name in JOB_FILES}})
                timings.append(time.perf_counter()-before)
            metrics.append(pd.read_csv(destination/"metrics.csv", dtype={"basin_id": str}))
            coverage.append(pd.read_csv(destination/"class_coverage.csv", dtype={"basin_id": str}))
            supports.append(pd.read_csv(destination/"target_support.csv", dtype={"basin_id": str}))
            progress.update()
            eta = np.mean(timings)*(len(jobs)-progress.n)/60 if timings else np.nan
            progress.set_postfix(basin=basin, direction=scenario, cached=cached, measured_ETA_min=f"{eta:.1f}")
    atomic_csv(output/"target_support.csv", pd.concat(supports, ignore_index=True))
    atomic_json(output/"analysis_audit.json", {"original_config_hash": config["config_hash"], "new_config_hash": stamp,
        "n_basins_requested": len(ids), "n_jobs_completed": len(jobs), "n_original_event_ids": len(events),
        "smoke": bool(args.smoke_basins), "completed_job_cache_hits": cached,
        "no_Q_training": True, "no_state_extraction": True, "no_event_subsampling": True,
        "no_old_results_overwritten": True, "no_class_reassignment": True, "short_label_only_omits_warm": True,
        "main_columns": ["7-day grid", "All flood peaks"], "main_row_targets": list(TARGETS),
        "wetness_CDF_fitted_within_each_CV_fit_block": True,
        "run_seconds_before_plotting": time.perf_counter()-started,
        "software": {"numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__}})
    summarize(output, ids, pd.concat(metrics, ignore_index=True), pd.concat(coverage, ignore_index=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
