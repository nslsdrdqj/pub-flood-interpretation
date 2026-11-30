"""Add a same-day rainfall memory control and rescore ALL existing peak classes.

Read-only access to completed frozen-state jobs; no Q-model calls or state
extraction. Only the new rainfall Ridge probes are fitted, using Train-only CV.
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

from workflow.experiment_splits import get_temporal_split
from workflow.paired_attribution_core import atomic_csv, atomic_json, fingerprint, sha256
from workflow.plot_state_probe_results import configure as configure_base, describe, draw_group, limits
from workflow.standardize_lstm_data import FoldDataProcessor
from workflow.state_probe_core import SEEDS, baseline_features, fit_task, scores

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "outputs/state_probing/three_targets"
TARGETS = ("swe_log", "precip_day", "soil")
CLASS_FOR = {"swe_log": 1, "precip_day": 2, "soil": 3}
CLASSES = {1: "Snowmelt-dominated floods", 2: "Recent precipitation-dominated floods",
           3: "Soil-moisture-dominated floods"}
TARGET_LABELS = {"swe_log": "SWE", "precip_day": "Daily precipitation", "soil": "Soil moisture"}
SCENARIOS = {"early_to_late": "Early to late", "late_to_early": "Late to early"}
ROLES = {"regional": "Regional-seen", "local": "Local"}
COLORS = {"regional": "#2868AD", "local": "#A66B32", "control": "#9299A1"}
METHODS = ["B", "c", "B+c", *[f"B+random_{s}" for s in SEEDS], "B+c_mismatched", "Seasonal"]
KEYS = ["scenario", "basin_id", "target", "role", "population", "event_class"]


def configure():
    configure_base()
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
        "font.size":7,"pdf.fonttype":42,"svg.fonttype":"none"})


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def verify_files(directory, marker, names):
    for name in names:
        if name not in marker["files"] or sha256(directory / name) != marker["files"][name]:
            raise ValueError(f"Source/completed file changed: {directory / name}")


def validate_config(config, project):
    protocol = config["protocol"]
    if config.get("synthetic", False):
        raise ValueError("Artificial input is not accepted by the research runner")
    if fingerprint(protocol) != config["config_hash"]:
        raise ValueError("Original run_config protocol fingerprint differs")
    ids = protocol["selected_basins"]
    if len(ids) != 370 or len(set(ids)) != 370 or any(len(b) != 8 or not b.isdigit() for b in ids):
        raise ValueError("Expected the unchanged fixed 370-basin source cohort")
    if set(protocol["scenarios"]) != set(SCENARIOS) or protocol["window_rows"] != 365:
        raise ValueError("Expected both directions and original 365-row states")
    if list(protocol["random_seeds"]) != list(SEEDS):
        raise ValueError("Random-state control seeds differ")
    # Do not replace or relax the frozen scientific sources to add this target.
    for name, expected in protocol["sources"].items():
        if sha256(project / name) != expected:
            raise ValueError(f"Frozen source changed: {name}; keep the original completed-run version")


def load_events(source, protocol, project):
    events = pd.read_csv(source / "selected_events.csv", dtype={"basin_id": str})
    required = {"scenario", "basin_id", "peak_date", "event_id", "new_class"}
    if required - set(events) or events[list(required)].isna().any().any():
        raise ValueError("Fixed catalog needs complete event IDs, dates and classes")
    events["peak_date"] = pd.to_datetime(events.peak_date).dt.strftime("%Y-%m-%d")
    expected = events.scenario + "|" + events.basin_id + "|" + events.peak_date
    if events.event_id.duplicated().any() or not expected.equals(events.event_id):
        raise ValueError("Duplicate or inconsistent original event IDs")
    events["new_class"] = pd.to_numeric(events.new_class, errors="raise").astype(int)
    if len(events) != 46440 or set(events.new_class) != {1, 2, 3}:
        raise ValueError("Expected all 46,440 original events and the original three labels")
    if events.groupby("new_class").size().to_dict() != {1: 6650, 2: 30328, 3: 9462}:
        raise ValueError("Original class counts changed; no reclustering/reassignment is allowed")
    for scenario in SCENARIOS:
        if set(events.loc[events.scenario.eq(scenario), "basin_id"]) != set(protocol["selected_basins"]):
            raise ValueError("Original event cohort has incomplete basin/direction coverage")
    original_catalog=project/"data/flood_events.csv"
    if not original_catalog.exists() or sha256(original_catalog)!=protocol["inputs"]["events"]:
        raise ValueError("Original input event catalog is missing/changed; preserve the fixed original catalog")
    reference=pd.read_csv(original_catalog,dtype={"basin_id":str}).set_index("event_id")
    fixed=events.set_index("event_id")
    if set(reference.index)!=set(fixed.index) or not reference.new_class.reindex(fixed.index).equals(fixed.new_class):
        raise ValueError("Saved event classes differ from the original input catalog")
    return events


def precipitation_series(processor, basin, fold, table, values, protocol, project):
    """Reconstruct exactly the imputed, float32-roundtripped P fed to the model."""
    scaler = processor.scaler(fold)
    if scaler.dynamic_features != ["prcp", "tmean"]:
        raise ValueError("Input dynamic feature order differs")
    refs = protocol["inputs"]
    if sha256(processor.basin_files[basin]) != refs["data"][basin]:
        raise ValueError(f"Original sourceData changed: {basin}")
    skey = f"{processor.temporal_split.scenario_id}/fold_{fold:02d}"
    if sha256(processor.scaler_path(fold)) != refs["scalers"][skey]:
        raise ValueError("Original scaler changed")
    prepared = processor._prepare(basin, fold, include_static=False)
    mean = np.asarray(scaler.dynamic_mean_by_basin[basin], dtype=np.float32)
    std = np.asarray(scaler.dynamic_std_by_basin[basin], dtype=np.float32)
    raw = prepared.dynamic * std + mean
    good = table.status.eq("ok").to_numpy()
    positions = table.loc[good, "position"].to_numpy(int)
    dates = pd.DatetimeIndex(prepared.dates)
    if not np.array_equal(dates[positions].values, pd.DatetimeIndex(table.loc[good, "date"]).values):
        raise ValueError("Source input dates differ from cached state endpoints")
    cached_dates = values["input_date_days"]
    expected_dates = np.stack([prepared.dates[p-364:p+1].astype("datetime64[D]").astype(np.int64) for p in positions])
    if not np.array_equal(cached_dates, expected_dates) or not np.array_equal(values["valid_table_rows"], np.flatnonzero(good)):
        raise ValueError("365 retained-row windows differ from original cached inputs")
    reconstructed = baseline_features(raw, positions, table.loc[good, "date"])
    if not np.allclose(reconstructed, values["B"][good], rtol=2e-5, atol=2e-5):
        raise ValueError("Reconstructed rainfall/temperature differs from cached baseline")
    return pd.Series(raw[:, 0].astype(float), index=dates)


def prediction_frame(table, target, role, y, pred):
    rows = []
    for name, prediction in pred.items():
        part = table.loc[table.split.eq("test"), ["date", "grid", "peak", "event_id", "status"]].copy()
        part["target"], part["role"], part["task"], part["readout"] = target, role, "anomaly", name
        keep = table.split.eq("test").to_numpy()
        part["reference"], part["prediction"] = y[keep], prediction[keep]
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def fit_precipitation(table, values, daily, scenario):
    """Only one new target, no model fitting/extraction and no storage refits."""
    split = get_temporal_split(scenario)
    frames, models, support, cv = [], {}, [], []
    for role in ROLES:
        state = values[role + "_trained"]
        features = {"B": values["B"], "c": state, "B+c": np.column_stack([values["B"], state])}
        features.update({f"B+random_{s}": np.column_stack([values["B"], values[f"{role}_random_{s}"]]) for s in SEEDS})
        y, pred, cv_rows, fits, supports, _ = fit_task(table, daily, features, split.train.start, split.train.end, "anomaly")
        frames.append(prediction_frame(table, "precip_day", role, y, pred))
        models[f"precip_day/{role}/anomaly"] = fits
        support.extend([dict(r, role=role, target="precip_day") for r in supports])
        cv.extend([dict(r, role=role, target="precip_day") for r in cv_rows])
    return pd.concat(frames, ignore_index=True), models, pd.DataFrame(support), pd.DataFrame(cv)


def rescore(predictions, models, events, basin, scenario):
    """Fixed predictions scored on the SAME dates for all supported methods.

    No class-specific probe fitting, Test-based tuning or event subsampling.
    All event classes are scored for ALL targets, not just the diagonal panels.
    """
    predictions = predictions[predictions.task.eq("anomaly")].copy()
    predictions["date"] = pd.to_datetime(predictions.date).dt.strftime("%Y-%m-%d")
    predictions["event_id"] = predictions.event_id.fillna("")
    if not pd.api.types.is_bool_dtype(predictions.grid) or not pd.api.types.is_bool_dtype(predictions.peak):
        raise ValueError("Prediction grid/peak flags must be boolean")
    if predictions.duplicated(["target", "role", "readout", "date"]).any():
        raise ValueError("Duplicate saved predictions")
    catalog = events.set_index("event_id")
    rows, coverage = [], []
    for (target, role), part in predictions.groupby(["target", "role"], sort=False):
        if set(part.readout) != set(METHODS):
            raise ValueError("Saved prediction methods differ from the frozen protocol")
        truth = part.pivot(index="date", columns="readout", values="reference")
        baseline_truth = truth["B"].to_numpy(float)
        if any(not np.allclose(truth[name], baseline_truth, equal_nan=True) for name in METHODS):
            raise ValueError("Readout methods have different reference targets")
        wide = part.pivot(index="date", columns="readout", values="prediction")
        info = part[part.readout.eq("B")].set_index("date").reindex(wide.index)
        peak_info = info[info.peak]
        if set(peak_info.event_id) != set(catalog.index):
            raise ValueError("A saved target/model does not cover every original peak")
        for date, event_id in peak_info.event_id.items():
            if str(catalog.loc[event_id, "peak_date"]) != date:
                raise ValueError("Saved peak ID/date mismatch")
        classes = info.event_id.map(catalog.new_class)
        finite = np.isfinite(baseline_truth) & info.status.eq("ok").to_numpy()
        for name in METHODS:
            if np.isfinite(wide[name]).any():
                finite &= np.isfinite(wide[name]).to_numpy()
        model = models[f"{target}/{role}/anomaly"]
        train_sd = model["B"].get("y_std", np.nan)
        train_sd = np.nan if train_sd is None else float(train_sd)
        definitions = [("grid", 0, info.grid), ("peaks", 0, info.peak)]
        definitions += [("peaks", c, info.peak & classes.eq(c)) for c in (1, 2, 3)]
        for population, event_class, mask in definitions:
            use = mask.to_numpy() & finite
            base = scores(baseline_truth[use], wide["B"].to_numpy()[use])
            denominator = base["mse"] / train_sd**2 if np.isfinite(train_sd) and train_sd > 1e-6 else np.nan
            for name in METHODS:
                metric = scores(baseline_truth[use], wide[name].to_numpy()[use])
                gain = 1 - metric["mse"] / base["mse"] if np.isfinite(denominator) and denominator > 1e-12 else np.nan
                rows.append(dict(scenario=scenario, basin_id=basin, target=target, role=role,
                    task="anomaly", population=population, event_class=event_class,
                    continuity="all_windows", readout=name, **metric, gain_vs_B=gain,
                    fit_status="reference" if name == "Seasonal" else model[name]["status"]))
            coverage.append(dict(scenario=scenario, basin_id=basin, target=target, role=role,
                population=population, event_class=event_class, n_requested=int(mask.sum()),
                n_scored=int(use.sum()), n_unscored=int(mask.sum()-use.sum()),
                n_class_has_one_event=bool(population == "peaks" and use.sum() == 1)))
    return pd.DataFrame(rows), pd.DataFrame(coverage)


def verify_original_metrics(new, original):
    """All-class/grid storage scores must reproduce the existing numerical result."""
    keys = ["target", "role", "population", "readout"]
    old = original[original.task.eq("anomaly") & original.continuity.eq("all_windows")]
    current = new[new.event_class.eq(0) & new.target.isin(["soil", "swe_log"])]
    matched = current.merge(old, on=keys, suffixes=("_new", "_old"), validate="one_to_one", how="outer", indicator=True)
    if not matched._merge.eq("both").all():
        raise ValueError("Storage target/model coverage differs from original metrics")
    for name in ("gain_vs_B", "mse", "n"):
        if not np.allclose(matched[name+"_new"], matched[name+"_old"], rtol=1e-8, atol=1e-10, equal_nan=True):
            raise ValueError(f"Stored storage {name} could not be replayed; no new figure was approved")


def derived_tables(metrics, ids, scenarios):
    if metrics.duplicated(KEYS + ["readout"]).any():
        raise ValueError("Duplicate basin target/model/class scores")
    wide = metrics.pivot(index=KEYS, columns="readout", values="gain_vs_B").reindex(columns=METHODS)
    available = pd.MultiIndex.from_tuples([(s,b,t,r,p,c) for s in scenarios for b in ids
        for t in TARGETS for r in ROLES for p,c in [("grid",0),("peaks",0),("peaks",1),("peaks",2),("peaks",3)]], names=KEYS)
    wide = wide.reindex(available)
    rnames = [f"B+random_{s}" for s in SEEDS]
    random = wide[rnames].median(axis=1).where(wide[rnames].notna().all(axis=1))
    methods = {"Trained": wide["B+c"], "Random": random, "Mismatch": wide["B+c_mismatched"]}
    distribution = pd.concat([v.rename("value").reset_index().assign(method=k) for k,v in methods.items()], ignore_index=True)
    controls = pd.concat([(methods["Trained"]-methods[k]).rename("value").reset_index().assign(
        comparison=f"Trained minus {k.lower()}") for k in ("Random", "Mismatch")], ignore_index=True)
    models = methods["Trained"].unstack("role")
    models = (models.regional-models.local).rename("value").reset_index()
    models["comparison"] = "Regional-seen minus Local"
    return distribution, controls, models


def make_figure(frame, scenario, kind, view, symlog):
    # Match the retained six-panel canvas and restrained axis/text styling.
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 472.08/72), squeeze=False)
    fig.subplots_adjust(left=.12, right=.985, bottom=.105, top=.905, hspace=.80, wspace=.40)
    for i, target in enumerate(TARGETS):
        own_class = CLASS_FOR[target]
        for j, population in enumerate(("grid", "peaks")):
            ax = axes[i,j]
            base = frame[frame.target.eq(target) & frame.scenario.eq(scenario)]
            event_class = own_class if view == "matched" and population == "peaks" else 0
            part = base[base.population.eq(population) & base.event_class.eq(event_class)]
            labels = ("Trained", "Random", "Mismatch") if kind == "gain" else ("Trained minus random", "Trained minus mismatch")
            offsets = (-.26,0,.26) if kind == "gain" else (-.17,.17)
            for x, role in enumerate(ROLES):
                counts=[]
                for offset, label in zip(offsets, labels):
                    group = part[part.role.eq(role) & part["method" if kind == "gain" else "comparison"].eq(label)]
                    style = label if kind == "gain" else ("Random" if label.endswith("random") else "Trained")
                    color = COLORS[role] if kind != "gain" or label == "Trained" else COLORS["control"]
                    counts.append(draw_group(ax, group, x*1.25+offset, color, style))
                ax.text(x*1.25,1.015,"n = "+"/".join(map(str,counts)),transform=ax.get_xaxis_transform(),ha="center",fontsize=7)
            ax.set_xticks([0,1.25],list(ROLES.values()))
            ax.set_xlim(-.54,1.79)
            heading = TARGET_LABELS[target]
            population_label = "7-day grid" if population == "grid" else ("Class flood peaks" if view == "matched" else "All flood peaks")
            letter="abcdef"[i*2+j]
            ax.text(-.01,1.18,f"({letter})",transform=ax.transAxes,fontsize=9,fontweight="bold",va="bottom")
            title=CLASSES[own_class] if view=="matched" and population=="peaks" else f"{heading} · {population_label}"
            ax.text(.10,1.18,title,transform=ax.transAxes,fontsize=7,va="bottom")
            ax.axhline(0,color="#9299A1",linewidth=.6,linestyle=":",zorder=0)
            limits(ax,part.value,symlog)
            ax.set_ylabel(("MSE reduction, G" if kind=="gain" else "Paired difference in G")+(" (symlog)" if symlog else ""))
            ax.spines["left"].set_color("#737E8A")
            ax.spines["bottom"].set_color("#737E8A")
            ax.tick_params(width=.7,length=3)
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#E2E7ED",linewidth=.5)
    if kind == "gain":
        handles=[Line2D([],[],marker="o",color="black",linestyle="",label="Trained state"),
            Line2D([],[],marker="o",color=COLORS["control"],markerfacecolor="none",linestyle="",label="Random (3-seed median)"),
            Line2D([],[],marker="x",color=COLORS["control"],linestyle="",label="Cross-year mismatch")]
    elif kind == "controls":
        handles=[Line2D([],[],marker="o",color="black",markerfacecolor="none",linestyle="",label="Trained minus random"),
            Line2D([],[],marker="o",color="black",linestyle="",label="Trained minus mismatch")]
    else:
        handles=[Line2D([],[],marker="o",color=COLORS["regional"],linestyle="",label="Regional-seen minus Local")]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.55,.017),ncol=len(handles),fontsize=7)
    return fig


CAPTION = """# Three-target frozen-state probes

No rainfall-runoff model was trained or called; all trained/random states are
reused from the completed 370-basin, two-direction run. Original soil and SWE
probes are NOT refitted. Their predictions are scored within the unchanged
three event classes, on identical finite dates across supported readouts.
All 46,440 original event IDs are retained and audited; unavailable targets or
probe support remain missing, never zero. General evaluation is the original
7-calendar-day endpoint grid, NOT a different input sequence length.

New target: same-day precipitation in mm/day, reconstructed from the SAME
CAMELS P input after original Train-mean imputation and float32 roundtrip.
This is an INPUT-MEMORY CONTROL, not an independently observed latent store.
The original B already contains 3/7/30/90/365-row P sums, T means and season.
Daily P is not an exact B column; neither a 3-day nor a 7-day P-sum target is
silently substituted. Its own 31-day Train climatology defines anomalies.
Ridge, 3 expanding Train-CV blocks, input-overlap purge, alpha selection, three
random seeds and cross-year mismatch follow the frozen original probe code.
No Test labels or event classes select the new probe's coefficients or alpha.

01: MAIN FIGURES, one per temporal direction. Three rows are SWE, daily P and
soil moisture; LEFT column is the 7-day Test grid; RIGHT is ALL flood peaks.
Every panel compares Regional-seen and Local with both controls. This column
definition follows the user's supplied probe figure, not temporal directions.
02: Supplementary diagonal class/target assessment: left remains the grid;
right is original class 1 with SWE, class 2 with daily P, class 3 with soil.
Titles follow the retained figures;
class 1 still includes the original rain-on-snow/residual cases and class 3
includes lagged cases. These titles do not independently prove their causes.
03: Within-basin trained-minus-random and trained-minus-mismatch G, left grid
and right ALL peaks, one figure per temporal direction. Model-difference
tables also include corresponding-class peaks. Positive control differences alone
do not ensure positive absolute G.

G = 1 - MSE(readout)/MSE(B); positive means lower target-decoding error than B.
SWE uses log(1+SWE/mm), soil uses the original 0–1 m target, and P uses mm/day.
Different rows predict DIFFERENT quantities and are not a mechanism ranking.
Dots: ALL finite basin scores; boxes: median and IQR; whiskers: 1.5 IQR.
All tails are retained. Symlog has a fixed linear core ±0.1; full linear
companions are also supplied. n counts valid basins in legend order, NOT
independent floods. No minimum class-event filter is imposed: one-event
scores are explicitly flagged in class_coverage.csv and require caution.
No inferential tests/p-values/CIs are added. Cohort Test-selection, spatial
dependence and shared Regional weights limit generalization. Decodability
does not establish causal use, water balance, or full runoff physics.
"""


def summarize(output, ids, scenarios, metrics, coverage):
    atomic_csv(output/"metrics.csv",metrics)
    atomic_csv(output/"class_coverage.csv",coverage)
    distribution,controls,models=derived_tables(metrics,ids,scenarios)
    for name,frame in [("distribution_source",distribution),("control_differences_source",controls),("model_differences_source",models)]:
        atomic_csv(output/(name+".csv"),frame)
    parts=[]
    for name,frame,groups in [("gain",distribution,KEYS[:1]+["target","population","event_class","role","method"]),
        ("control_difference",controls,["scenario","target","population","event_class","role","comparison"]),
        ("model_difference",models,["scenario","target","population","event_class","comparison"])]:
        parts.append(describe(frame,groups).rename(columns={"method":"comparison"}).assign(table=name))
    atomic_csv(output/"summary.csv",pd.concat(parts,ignore_index=True))
    configure()
    figures=output/"figures"
    figures.mkdir(exist_ok=True)
    jobs=[(f"{stem}_{scenario}_3x2",frame,kind,view,scenario) for stem,frame,kind,view in
        [("01_gain",distribution,"gain","all"),("02_class_matched_gain",distribution,"gain","matched"),
         ("03_control_differences",controls,"controls","all")] for scenario in scenarios]
    for i,(stem,frame,kind,view,scenario) in enumerate(jobs,1):
        print(f"[FIGURE {i}/{len(jobs)}] {stem}",flush=True)
        for symlog in (True,False):
            fig=make_figure(frame,scenario,kind,view,symlog)
            for suffix in (".png",".pdf",".svg"):
                fig.savefig(figures/(stem+("_symlog" if symlog else "_linear_full")+suffix),dpi=600,facecolor="white")
            plt.close(fig)
    (output/"CAPTIONS.md").write_text(CAPTION,encoding="utf-8")
    archive=output.with_name(output.name+"_return.zip")
    # Deliberately exclude per-job predictions, state arrays and checkpoints.
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,allowZip64=True) as zipped:
        for path in sorted(output.iterdir()):
            if path.is_file(): zipped.write(path,path.name)
        for path in sorted(figures.iterdir()): zipped.write(path,"figures/"+path.name)
    print(f"[RETURN THIS] {archive} ({archive.stat().st_size/2**20:.1f} MiB)",flush=True)


def main(argv=None):
    started=time.perf_counter()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir",type=Path,default=ROOT/"outputs/state_probing/outputs_all370_both")
    parser.add_argument("--output-dir",type=Path,default=STAGE/"outputs_daily_precip")
    parser.add_argument("--project-dir",type=Path,default=ROOT)
    parser.add_argument("--smoke-basins",type=int,default=0)
    parser.add_argument("--cpu-threads",type=int,default=2)
    args=parser.parse_args(argv)
    source,output,project=args.source_dir.resolve(),args.output_dir.resolve(),args.project_dir.resolve()
    if source==output or source in output.parents or output in source.parents:
        raise ValueError("Use a separate output tree; original results are read-only")
    config=json.loads((source/"run_config.json").read_text(encoding="utf-8"))
    validate_config(config,project)
    protocol=config["protocol"]
    events=load_events(source,protocol,project)
    ids=protocol["selected_basins"]
    if args.smoke_basins:
        if args.smoke_basins<1 or args.smoke_basins>370: raise ValueError("Invalid smoke basin count")
        ids=sorted(ids)[:args.smoke_basins]
        output=output.with_name(output.name+f"_smoke{args.smoke_basins}")
        events=events[events.basin_id.isin(ids)].copy()
    if args.cpu_threads<1:
        raise ValueError("CPU thread count must be positive")
    if output.exists() and any(output.iterdir()) and not (output/"run_config.json").exists():
        raise ValueError("Nonempty output directory belongs to another task; choose a NEW directory")
    output.mkdir(parents=True,exist_ok=True)
    settings={"source_run_config_sha256":sha256(source/"run_config.json"),"source_config_hash":config["config_hash"],
        "selected_events_sha256":sha256(source/"selected_events.csv"),"target":"same-day CAMELS precipitation, original imputed model input",
        "task":"anomaly","window_rows":365,"no_storage_refits":True,"no_state_extraction":True,
        "selected_basins":ids,"scenarios":list(SCENARIOS),"smoke_basins":args.smoke_basins,
        "sources":{name:sha256(project/name) for name in ["workflow/run_state_probe_three_targets.py","workflow/plot_state_probe_results.py"]}}
    stamp=fingerprint(settings)
    cfgpath=output/"run_config.json"
    if cfgpath.exists() and json.loads(cfgpath.read_text())["config_hash"]!=stamp:
        raise ValueError("Options/inputs/code changed; choose a NEW output directory")
    atomic_json(cfgpath,{"config_hash":stamp,"protocol":settings,"synthetic":False})
    atomic_csv(output/"selected_events.csv",events)
    processors={s:FoldDataProcessor(project/"sourceData",project/"folds.csv",project/"scalers",get_temporal_split(s)) for s in SCENARIOS}
    jobs=[(s,b) for s in SCENARIOS for b in ids]
    parts,covers,timings=[],[],[]
    cache_count=0
    with threadpool_limits(limits=args.cpu_threads), tqdm(total=len(jobs),desc="Three-target total",unit="basin-direction",dynamic_ncols=True) as bar:
        for scenario,basin in jobs:
            before=time.perf_counter()
            original=source/"basins"/scenario/basin
            marker=json.loads((original/"complete.json").read_text())
            if marker["config_hash"]!=config["config_hash"]:
                raise ValueError("Original completed job fingerprint differs")
            destination=output/"basins"/scenario/basin
            done=destination/"complete.json"
            names=["states.npz","endpoints.csv","extraction.json","predictions.csv","readouts.json","metrics.csv"]
            if done.exists():
                completed=json.loads(done.read_text())
                if completed["config_hash"]!=stamp or completed["source_marker_sha256"]!=sha256(original/"complete.json"):
                    raise ValueError("New/old completion fingerprint changed")
                verify_files(original,marker,names)
                verify_files(destination,completed,list(completed["files"]))
                cache_count+=1
            else:
                verify_files(original,marker,names)
                table=pd.read_csv(original/"endpoints.csv",parse_dates=["date"])
                table["event_id"]=table.event_id.fillna("")
                own=events[events.scenario.eq(scenario)&events.basin_id.eq(basin)]
                if set(table.loc[table.peak,"event_id"])!=set(own.event_id):
                    raise ValueError("Cached endpoints do not match unchanged catalog")
                meta=json.loads((original/"extraction.json").read_text())
                if meta["config_hash"]!=config["config_hash"] or meta["scenario"]!=scenario or meta["basin_id"]!=basin:
                    raise ValueError("Cached extraction metadata differs")
                with np.load(original/"states.npz",allow_pickle=False) as cache:
                    values={name:cache[name] for name in cache.files}
                daily=precipitation_series(processors[scenario],basin,int(meta["regional_fold"]),table,values,protocol,project)
                precip,pmodels,support,cv=fit_precipitation(table,values,daily,scenario)
                saved=pd.read_csv(original/"predictions.csv",dtype={"event_id":str})
                saved=saved[saved.task.eq("anomaly")]
                models=json.loads((original/"readouts.json").read_text())
                models.update(pmodels)
                predictions=pd.concat([saved,precip],ignore_index=True)
                scored,coverage=rescore(predictions,models,own,basin,scenario)
                verify_original_metrics(scored,pd.read_csv(original/"metrics.csv"))
                atomic_csv(destination/"metrics.csv",scored)
                atomic_csv(destination/"class_coverage.csv",coverage)
                atomic_csv(destination/"precip_predictions.csv",precip)
                atomic_csv(destination/"precip_support.csv",support)
                atomic_csv(destination/"precip_cv.csv",cv)
                atomic_json(destination/"precip_readouts.json",clean(pmodels))
                names_out=["metrics.csv","class_coverage.csv","precip_predictions.csv","precip_support.csv","precip_cv.csv","precip_readouts.json"]
                verify_files(original,marker,names)
                atomic_json(done,{"config_hash":stamp,"source_marker_sha256":sha256(original/"complete.json"),
                    "files":{name:sha256(destination/name) for name in names_out}})
                timings.append(time.perf_counter()-before)
            parts.append(pd.read_csv(destination/"metrics.csv",dtype={"basin_id":str}))
            covers.append(pd.read_csv(destination/"class_coverage.csv",dtype={"basin_id":str}))
            bar.update()
            eta=np.mean(timings)*(len(jobs)-bar.n)/60 if timings else np.nan
            bar.set_postfix(basin=basin,cached=cache_count,measured_ETA_min=f"{eta:.1f}")
    atomic_json(output/"analysis_audit.json",{"original_config_hash":config["config_hash"],"new_config_hash":stamp,
        "n_basins_requested":len(ids),"n_jobs_completed":len(jobs),"n_original_event_ids":len(events),
        "smoke":bool(args.smoke_basins),"source_storage_metrics_replayed":True,
        "no_Q_training":True,"no_state_extraction":True,"no_storage_refits":True,
        "no_event_subsampling":True,"no_score_clipping":True,
        "main_columns":["7-day grid","All flood peaks"],"main_row_targets":list(TARGETS),
        "completed_job_cache_hits":cache_count,"run_seconds_before_plotting":time.perf_counter()-started,
        "software":{"numpy":np.__version__,"pandas":pd.__version__,"matplotlib":matplotlib.__version__}})
    summarize(output,ids,list(SCENARIOS),pd.concat(parts,ignore_index=True),pd.concat(covers,ignore_index=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
