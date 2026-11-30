"""Read-only, standalone distribution figures for completed frozen-state probes.

No torch, checkpoints, state arrays, long predictions, training or new scores.
All finite basin scores/tails are retained; paired differences use matched IDs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {"early_to_late": "Early to late", "late_to_early": "Late to early"}
TARGETS = {"soil": "Soil moisture", "swe_log": "SWE"}
ROLES = {"regional": "Regional-seen", "local": "Local"}
COLORS = {"regional": "#2d63a6", "local": "#ae743c", "control": "#9299a1"}
METHODS = ("Trained", "Random", "Mismatch")
KEYS = ["scenario", "basin_id", "target", "role", "population"]
LINTHRESH = .1


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def configure():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.titlesize": 9, "axes.titleweight": "normal",
        "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
        "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600})


def load_results(directory):
    config_path, metrics_path = directory / "run_config.json", directory / "metrics.csv"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    protocol = config["protocol"]
    scenarios = protocol.get("scenarios") or [protocol["scenario"]]
    cohort = [str(b).zfill(8) for b in protocol["selected_basins"]]
    if not cohort or len(set(cohort)) != len(cohort) or any(len(b) != 8 or not b.isdigit() for b in cohort):
        raise ValueError("Invalid/duplicate configured basin cohort")
    if not scenarios or len(set(scenarios)) != len(scenarios) or set(scenarios) - set(SCENARIOS):
        raise ValueError("Invalid/duplicate temporal directions")
    seeds = protocol["random_seeds"]
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Expected the declared three random-state controls")
    metrics = pd.read_csv(metrics_path, dtype={"basin_id": str})
    if "scenario" not in metrics:
        if len(scenarios) != 1:
            raise ValueError("Multi-direction metrics require a scenario column")
        metrics["scenario"] = scenarios[0]
    required = set(KEYS + ["task", "continuity", "readout", "gain_vs_B", "mse", "n", "fit_status"])
    if required - set(metrics):
        raise ValueError(f"Missing metrics columns: {sorted(required - set(metrics))}")
    metrics["basin_id"] = metrics.basin_id.str.zfill(8)
    if set(metrics.basin_id) - set(cohort) or set(metrics.scenario) - set(scenarios):
        raise ValueError("Metrics contain basins/directions outside the configured cohort")
    selected = metrics[metrics.task.eq("anomaly") & metrics.continuity.eq("all_windows")].copy()
    if set(selected.target) - set(TARGETS) or set(selected.role) - set(ROLES) or set(selected.population) - {"grid", "peaks"}:
        raise ValueError("Unknown target/model/population in anomaly metrics")
    if selected.duplicated(KEYS + ["readout"]).any():
        raise ValueError("Duplicate basin/model/task/population/readout metrics")
    jobs = set(zip(selected.loc[selected.target.eq("soil"), "scenario"], selected.loc[selected.target.eq("soil"), "basin_id"]))
    if jobs != {(s, b) for s in scenarios for b in cohort}:
        raise ValueError("Root metrics are incomplete for the configured basin-direction jobs")
    if np.isinf(selected.gain_vs_B.to_numpy(float)).any():
        raise ValueError("Infinite G is not a plottable score; inspect the original metrics")
    random_names = [f"B+random_{seed}" for seed in seeds]
    needed = ["B", "B+c", "B+c_mismatched", *random_names]
    if any(set(needed) - set(part.readout) for _, part in selected.groupby(KEYS, sort=False)):
        raise ValueError("A basin/model/population is missing required readout rows")
    wide = selected.pivot(index=KEYS, columns="readout", values="gain_vs_B")
    mse = selected.pivot(index=KEYS, columns="readout", values="mse")
    if set(needed) - set(wide):
        raise ValueError("Missing required readout/control columns")
    expected_soil = {(s, b, "soil", r, p) for s in scenarios for b in cohort for r in ROLES for p in ("grid", "peaks")}
    if expected_soil - set(wide.index):
        raise ValueError("Root metrics are missing soil model/population groups")
    for name in needed:
        finite = np.isfinite(wide[name])
        expected = 1 - mse.loc[finite, name] / mse.loc[finite, "B"]
        if not np.allclose(wide.loc[finite, name], expected, rtol=1e-8, atol=1e-10):
            raise ValueError(f"Stored G/MSE ratio differs for {name}; no score correction was made")
    index = pd.MultiIndex.from_product([scenarios, cohort, TARGETS, ROLES, ("grid", "peaks")], names=KEYS)
    wide = wide.reindex(index)
    # No median from a partial seed set: undefined controls remain undefined.
    random = wide[random_names].median(axis=1).where(wide[random_names].notna().all(axis=1))
    columns = {"Trained": wide["B+c"], "Random": random, "Mismatch": wide["B+c_mismatched"]}
    distribution = pd.concat([values.rename("value").reset_index().assign(method=name)
                              for name, values in columns.items()], ignore_index=True)
    controls = pd.concat([(columns["Trained"] - columns[name]).rename("value").reset_index().assign(
                          comparison=f"Trained minus {name.lower()}") for name in ("Random", "Mismatch")], ignore_index=True)
    trained = columns["Trained"].unstack("role")
    models = (trained.regional - trained.local).rename("value").reset_index()
    models["comparison"] = "Regional-seen minus Local"
    audit = {"input_metric_rows": len(metrics), "display_metric_rows": len(selected),
        "display_filter": "task=anomaly; continuity=all_windows; grid and all original peaks",
        "configured_basins": len(cohort), "configured_jobs": len(cohort)*len(scenarios),
        "scenarios": scenarios, "random_seeds": seeds, "no_sampling": True, "no_clipping": True,
        "no_score_recalculation": True, "symlog_linear_core": [-LINTHRESH, LINTHRESH],
        "undefined_values": "Preserved as NaN, never zero; per-group counts in summary.csv",
        "source_hashes": {"run_config.json": sha256(config_path), "metrics.csv": sha256(metrics_path)}}
    return config, selected, distribution, controls, models, audit


def describe(frame, groups):
    rows = []
    for key, part in frame.groupby(groups, sort=False, dropna=False):
        values = part.value.to_numpy(float)
        finite = values[np.isfinite(values)]
        rows.append(dict(zip(groups, key if isinstance(key, tuple) else (key,)),
            n_requested=len(values), n_valid=len(finite), n_undefined=int((~np.isfinite(values)).sum()),
            median=float(np.median(finite)) if len(finite) else np.nan,
            q25=float(np.quantile(finite, .25)) if len(finite) else np.nan,
            q75=float(np.quantile(finite, .75)) if len(finite) else np.nan,
            minimum=float(np.min(finite)) if len(finite) else np.nan,
            maximum=float(np.max(finite)) if len(finite) else np.nan,
            n_positive=int((finite > 0).sum()), n_zero=int((finite == 0).sum()), n_negative=int((finite < 0).sum()),
            fraction_positive=float(np.mean(finite > 0)) if len(finite) else np.nan))
    return pd.DataFrame(rows)


def jitter(basins):
    # Deterministic layout by ID only; no outcome-dependent ordering or sampling.
    return np.array([(int(hashlib.sha256(str(b).encode()).hexdigest()[:8], 16)/0xffffffff-.5)*.12 for b in basins])


def draw_group(ax, part, position, color, kind="Trained"):
    valid = part[np.isfinite(part.value)]
    if valid.empty:
        return 0
    values = valid.value.to_numpy(float)
    # All observations, including outliers, appear here; box fliers are not duplicated.
    marker = {"Trained": "o", "Random": "o", "Mismatch": "x"}.get(kind, "o")
    style = {"facecolors": "none", "edgecolors": color} if kind == "Random" else {"color": color}
    ax.scatter(position+jitter(valid.basin_id), values, s=4.5, marker=marker, alpha=.24,
               linewidths=.35 if kind in ("Random", "Mismatch") else 0, zorder=2, rasterized=True, **style)
    box = ax.boxplot([values], positions=[position], widths=.19, patch_artist=True, showfliers=False,
        whis=1.5, manage_ticks=False, medianprops={"color": "black", "linewidth": 1.0},
        boxprops={"edgecolor": color, "linewidth": .7}, whiskerprops={"color": color, "linewidth": .65},
        capprops={"color": color, "linewidth": .65}, zorder=3)
    box["boxes"][0].set_facecolor(matplotlib.colors.to_rgba(color, .13))
    return len(values)


def limits(ax, values, symlog):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    low, high = (min(float(finite.min()), 0.), max(float(finite.max()), 0.)) if len(finite) else (-.1, .1)
    if low == high:
        low, high = low-.1, high+.1
    if symlog:
        ax.set_yscale("symlog", linthresh=LINTHRESH, base=10)
        transform = ax.yaxis.get_transform()
        extent = transform.transform(np.array([low, high]))
        pad = max(float(extent[1]-extent[0])*.08, .01)
        low, high = transform.inverted().transform(extent + np.array([-pad, pad]))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(5))
        pad = (high-low)*.08
        low, high = low-pad, high+pad
    ax.set_ylim(low, high)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))


def make_figure(frame, scenarios, kind, population=None, symlog=True):
    fig, axes = plt.subplots(2, len(scenarios), squeeze=False, figsize=(7.2047244, 5.5118110))  # 183 x 140 mm
    fig.subplots_adjust(left=.12, right=.98, bottom=.13, top=.85, hspace=.82, wspace=.43)
    for i, target in enumerate(TARGETS):
        for j, scenario in enumerate(scenarios):
            ax = axes[i, j]
            part = frame[frame.target.eq(target) & frame.scenario.eq(scenario)]
            if population is not None:
                part = part[part.population.eq(population)]
            ax.set_title(f"({'abcd'[i*len(scenarios)+j]}) {TARGETS[target]} · {SCENARIOS[scenario]}", loc="left", pad=18, fontsize=9)
            ax.axhline(0, color="#a3a9b0", linewidth=.6, linestyle=":", zorder=0)
            if kind == "distribution":
                for x, role in enumerate(ROLES):
                    counts = []
                    for offset, method in zip((-.26, 0, .26), METHODS):
                        group = part[part.role.eq(role) & part.method.eq(method)]
                        color = COLORS[role] if method == "Trained" else COLORS["control"]
                        counts.append(draw_group(ax, group, x*1.25+offset, color, method))
                    ax.text(x*1.25, 1.02, "n = " + "/".join(map(str, counts)), transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
                ax.set_xticks([0, 1.25], list(ROLES.values()))
                ax.set_xlim(-.54, 1.79)
            elif kind == "controls":
                for x, role in enumerate(ROLES):
                    counts = []
                    for offset, name in zip((-.17, .17), ("Trained minus random", "Trained minus mismatch")):
                        group = part[part.role.eq(role) & part.comparison.eq(name)]
                        counts.append(draw_group(ax, group, x*1.25+offset, COLORS[role], "Random" if name.endswith("random") else "Trained"))
                    ax.text(x*1.25, 1.02, "n = " + "/".join(map(str, counts)), transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
                ax.set_xticks([0, 1.25], list(ROLES.values()))
                ax.set_xlim(-.54, 1.79)
            else:
                for x, pop in enumerate(("grid", "peaks")):
                    count = draw_group(ax, part[part.population.eq(pop)], x, COLORS["regional"])
                    ax.text(x, 1.02, f"n = {count}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
                ax.set_xticks([0, 1], ["7-day grid", "Flood peaks"])
                ax.set_xlim(-.4, 1.4)
            limits(ax, part.value, symlog)
            ylabel = "MSE reduction, G" if kind == "distribution" else "Paired difference in G"
            ax.set_ylabel(ylabel + (" (symlog)" if symlog else ""))
            ax.tick_params(width=.65, length=3)
    if kind == "distribution":
        handles = [Line2D([], [], marker="o", color="black", linestyle="", label="Trained state"),
            Line2D([], [], marker="o", color=COLORS["control"], markerfacecolor="none", linestyle="", label="Random states (3-seed median)"),
            Line2D([], [], marker="x", color=COLORS["control"], linestyle="", label="Cross-year mismatch")]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .995), ncol=3, columnspacing=1.2)
    elif kind == "controls":
        handles = [Line2D([], [], marker="o", color="black", markerfacecolor="none", linestyle="", label="Trained minus random"),
                   Line2D([], [], marker="o", color="black", linestyle="", label="Trained minus mismatch")]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .995), ncol=2)
    return fig


def save(fig, stem, synthetic, dpi=600):
    if synthetic:
        fig.text(.5, .035, "SYNTHETIC SOFTWARE TEST — NOT RESEARCH RESULTS", ha="center", fontsize=7, color="black")
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(stem.with_suffix(suffix), dpi=dpi, facecolor="white")
    plt.close(fig)


CAPTIONS = """# Frozen-state probe distributions

01: Seven-calendar-day Test grid. 02: All original Test flood peaks. Rows: soil
moisture (0–1 m) and SWE; columns: temporal directions. Dots: individual basins,
equal basin weight, all finite scores shown without subsampling. Three boxes per
model, left to right: trained B+c, median of all three B+random-state seeds, and
B+c with cross-year mismatched Train labels. Top counts follow the same order.
Boxes: 25th–75th percentiles, middle line: median; whiskers: most extreme observed
values within 1.5 IQR. Every outlier is already drawn as a dot. IQR is NOT a CI.

G = 1 − MSE(readout)/MSE(B), using the previously fitted seasonal-anomaly task.
B uses the declared seasonal/P–T summaries. Scores are read, not refitted. G=0.2
means 20% lower MSE than B; G=0 means no gain; G=−1 means twice B's MSE.
This is storage-decoding skill, not flow NSE or SHAP attribution.

03/04: Within-basin trained G minus random-median G or mismatch G, on the grid
and peaks, respectively. Positive differences indicate better decoding by the
trained state than that control; positive differences alone do not ensure G>0.
05: Within-basin Regional-seen minus Local trained-state G, grid and peaks apart.
Each difference requires both relevant basin scores; unavailable scores remain
NaN and appear in source tables/counts, never as zero.

The preferred _symlog views retain every value with a fixed linear core ±0.1 and
logarithmic tails. The _linear_full views also retain every value. Neither view
clips scores, removes extreme basins, or changes numerical results. Same units
and transformation are used across corresponding panels; tick ranges follow the
observed full range. Unavailable SWE/physical support is not a no-snow zero.

No inferential p-values/CIs are introduced. Basins share regional weights and may
be spatially dependent. Historical Test-selected cohort limits generalization.
Storage decodability does not establish causal use, mass conservation, or a
complete learned runoff mechanism. The original method/source files, checkpoints,
The tool reads the existing run metadata and writes diagnostic plots to its output directory.
"""


def run(results, destination, dpi=600):
    results, destination = results.resolve(), destination.resolve()
    if destination == results or results in destination.parents or destination in results.parents:
        raise ValueError("Use a separate sibling output directory, not the result tree or its parent")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Figure destination is not empty; choose a NEW figure directory")
    archive = destination.with_name(destination.name + "_return.zip")
    if archive.exists():
        raise ValueError("Return archive already exists; choose a new figure directory")
    started = time.perf_counter()
    config, selected, distribution, controls, models, audit = load_results(results)
    destination.mkdir(parents=True, exist_ok=True)
    figures = destination / "figures"
    figures.mkdir()
    configure()
    synthetic = bool(config.get("synthetic", False))
    tasks = [("01_grid_gain", distribution, "distribution", "grid"),
             ("02_peak_gain", distribution, "distribution", "peaks"),
             ("03_grid_control_differences", controls, "controls", "grid"),
             ("04_peak_control_differences", controls, "controls", "peaks"),
             ("05_regional_minus_local", models, "models", None)]
    completed_plots = 0
    for stem, frame, kind, population in tasks:
        for symlog in (True, False):
            name = stem + ("_symlog" if symlog else "_linear_full")
            print(f"[PLOT {completed_plots+1}/10] {name}", flush=True)
            fig = make_figure(frame, audit["scenarios"], kind, population, symlog)
            save(fig, figures / name, synthetic, dpi)
            completed_plots += 1
            eta = (time.perf_counter()-started)/completed_plots*(10-completed_plots)
            print(f"[SAVED {completed_plots}/10] estimated remaining {eta:.0f}s", flush=True)
    for name, frame in (("source_metrics_anomaly", selected), ("distribution_source", distribution),
                        ("control_differences_source", controls), ("model_differences_source", models)):
        frame.to_csv(destination / f"{name}.csv", index=False, encoding="utf-8-sig")
    summary = pd.concat([describe(distribution, ["scenario", "target", "population", "role", "method"]).rename(columns={"method": "comparison"}).assign(table="gain"),
        describe(controls, ["scenario", "target", "population", "role", "comparison"]).assign(table="control_difference"),
        describe(models, ["scenario", "target", "population", "comparison"]).assign(table="model_difference")], ignore_index=True)
    summary.to_csv(destination / "summary.csv", index=False, encoding="utf-8-sig")
    write_json(destination / "source_run_config.json", config)
    for name in ("support.csv", "model_audit.csv", "event_coverage.csv", "selected_basins.csv", "selected_events.csv"):
        path = results / name
        if path.exists():
            shutil.copyfile(path, destination / ("source_" + name))
            audit["source_hashes"][name] = sha256(path)
    audit.update(synthetic=synthetic, elapsed_seconds=time.perf_counter()-started,
        plot_script_sha256=sha256(Path(__file__)),
        software={"numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__})
    for name, expected in audit["source_hashes"].items():
        if sha256(results / name) != expected:
            raise ValueError(f"Source changed during plotting: {name}")
    write_json(destination / "plot_audit.json", audit)
    (destination / "CAPTIONS.md").write_text(CAPTIONS, encoding="utf-8")
    # Only the independent new figure directory is packed: no state NPZ or long predictions.
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zipped:
        for path in sorted(destination.rglob("*")):
            if path.is_file():
                zipped.write(path, path.relative_to(destination))
    print(f"[DONE] Figures: {figures}")
    print(f"[RETURN THIS] {archive} ({archive.stat().st_size/2**20:.1f} MiB)")
    return archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "outputs/state_probing/outputs_all370_both")
    parser.add_argument("--figure-dir", type=Path)
    args = parser.parse_args(argv)
    destination = args.figure_dir or args.results_dir.with_name(args.results_dir.name + "_figures_" + time.strftime("%Y%m%d_%H%M%S"))
    run(args.results_dir, destination)


if __name__ == "__main__":
    main()
