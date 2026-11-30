"""All-basin quantitative probe figures. Uses 7 and 9 pt typography.

All available basin observations are shown, including negative gains. No sampling.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from workflow.experiment_splits import get_temporal_split

from workflow.plot_state_probe_demo import COLORS, ROLES, TARGETS, configure, label, series_figures

NAMES = {"early_to_late": "Early to late", "late_to_early": "Late to early"}


def save(fig, stem, synthetic=False):
    if synthetic and not any("SYNTHETIC" in t.get_text() for t in fig.texts):
        fig.text(.5, .995, "SYNTHETIC SOFTWARE TEST · NOT RESEARCH RESULTS", ha="center", va="top", fontsize=7)
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def comparison_figure(metrics, scenarios, population, directory, synthetic=False):
    frame = metrics[(metrics.task == "anomaly") & (metrics.population == population) &
                    (metrics.continuity == "all_windows")]
    fig, axes = plt.subplots(2, len(scenarios), squeeze=False, figsize=(7.2047244, 5.5118110))
    fig.subplots_adjust(left=.10, right=.98, bottom=.15, top=.91, hspace=.62, wspace=.38)
    for i, target in enumerate(TARGETS):
        for j, scenario in enumerate(scenarios):
            ax = axes[i, j]
            part = frame[(frame.target == target) & (frame.scenario == scenario)]
            label(ax, "abcd"[i*len(scenarios)+j], f"{TARGETS[target]} · {NAMES[scenario]}")
            ax.axhline(0, color="#a3a9b0", lw=.6, ls=":", zorder=0)
            ids = sorted(part.basin_id.unique())
            offsets = dict(zip(ids, np.linspace(-.14, .14, len(ids))))
            for x, role in enumerate(ROLES):
                group = part[part.role == role]
                real = group[group.readout == "B+c"].set_index("basin_id").gain_vs_B
                random = group[group.readout.str.startswith("B+random_")].groupby("basin_id").gain_vs_B.median()
                mismatch = group[group.readout == "B+c_mismatched"].set_index("basin_id").gain_vs_B
                for basin in ids:
                    dx = offsets[basin]
                    a, b, c = real.get(basin, np.nan), random.get(basin, np.nan), mismatch.get(basin, np.nan)
                    if np.isfinite(a) and np.isfinite(b):
                        ax.plot([x+dx]*2, [a, b], color="#d6d9dc", lw=.3, alpha=.5, zorder=0, rasterized=True)
                    ax.scatter(x+dx, a, c=COLORS[role], s=8, alpha=.65, zorder=3, linewidths=0, rasterized=True)
                    ax.scatter(x+dx, b, s=8, facecolors="none", edgecolors=COLORS["control"], linewidths=.4, alpha=.5, zorder=2, rasterized=True)
                    ax.scatter(x+dx, c, c=COLORS["control"], s=8, marker="x", linewidths=.4, alpha=.4, zorder=1, rasterized=True)
                finite = real[np.isfinite(real)]
                if len(finite):
                    lo, med, hi = finite.quantile([.25, .5, .75])
                    ax.errorbar(x+.25, med, yerr=[[med-lo], [hi-med]], fmt="D", color=COLORS[role],
                                markersize=4, elinewidth=1.5, capsize=0, zorder=4)
                ax.text(x, 1.02, f"n = {len(finite)}", transform=ax.get_xaxis_transform(), va="bottom", ha="center", fontsize=7)
            ax.set_xticks([0, 1], list(ROLES.values()))
            ax.set_xlim(-.4, 1.45)
            ax.set_ylabel("MSE reduction relative to baseline")
            ax.margins(y=.2)
        limits = [ax.get_ylim() for ax in axes[i]]
        for ax in axes[i]:
            ax.set_ylim(min(v[0] for v in limits), max(v[1] for v in limits))
    handles = [Line2D([], [], marker="o", color=COLORS["reference"], ls="", label="Trained state"),
               Line2D([], [], marker="o", color=COLORS["control"], ls="", markerfacecolor="white", label="Random states (3-seed median)"),
               Line2D([], [], marker="x", color=COLORS["control"], ls="", label="Cross-year mismatch"),
               Line2D([], [], marker="D", color=COLORS["reference"], label="Basin median and IQR")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .01), ncol=2)
    stem = directory / ("01_anomaly_grid_gain" if population == "grid" else "02_anomaly_peak_gain")
    # Preserve the full linear range; separate symlog view also keeps all tails.
    save(fig, stem, synthetic)
    for ax in axes.flat:
        ax.set_yscale("symlog", linthresh=.1)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))
        ax.set_ylabel("MSE reduction (symlog scale)")
    save(fig, stem.with_name(stem.name + "_symlog"), synthetic)
    return stem


def paired_figure(paired, scenarios, directory, synthetic=False):
    data = paired[(paired.task == "anomaly") & (paired.population == "grid") & (paired.continuity == "all_windows")]
    fig, axes = plt.subplots(2, len(scenarios), squeeze=False, figsize=(7.2047244, 4.7244094))
    fig.subplots_adjust(left=.10, right=.98, bottom=.12, top=.91, hspace=.65, wspace=.38)
    for i, target in enumerate(TARGETS):
        for j, scenario in enumerate(scenarios):
            ax = axes[i, j]
            label(ax, "abcd"[i*len(scenarios)+j], f"{TARGETS[target]} · {NAMES[scenario]}")
            values = data[(data.target == target) & (data.scenario == scenario)].regional_minus_local_gain
            values = values[np.isfinite(values)].to_numpy()
            ax.axhline(0, color="#a3a9b0", lw=.6, ls=":")
            ax.scatter(np.linspace(-.15, .15, len(values)), values, s=9, color=COLORS["regional"], alpha=.6, linewidths=0, rasterized=True)
            if len(values):
                lo, med, hi = np.quantile(values, [.25, .5, .75])
                ax.errorbar(.3, med, yerr=[[med-lo], [hi-med]], fmt="D", color=COLORS["reference"], capsize=0, elinewidth=1.5, markersize=4)
            ax.text(.02, .97, f"n = {len(values)}", transform=ax.transAxes, va="top", fontsize=7)
            ax.set_xticks([0], ["Regional-seen − Local"])
            ax.set_xlim(-.35, .5)
            ax.set_ylabel("Difference in MSE reduction")
            ax.margins(y=.2)
    save(fig, directory / "03_paired_model_gain_difference", synthetic)


def plot_outputs(output):
    output = Path(output)
    config = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    scenarios = config["protocol"]["scenarios"]
    synthetic = config.get("synthetic", False)
    directory = output / ("synthetic_qa_figures" if synthetic else "figures")
    directory.mkdir(parents=True, exist_ok=True)
    configure()
    # Explicit local typography contract as well as shared configuration.
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})
    metrics = pd.read_csv(output / "metrics.csv", dtype={"basin_id": str})
    paired = pd.read_csv(output / "paired_gain.csv", dtype={"basin_id": str})
    comparison_figure(metrics, scenarios, "grid", directory, synthetic)
    comparison_figure(metrics, scenarios, "peaks", directory, synthetic)
    paired_figure(paired, scenarios, directory, synthetic)
    case_file = Path(__file__).resolve().parents[1] / "analysis/stage08_state_probing/inputs/demo_basins_6.csv"
    cases = pd.read_csv(case_file, dtype={"basin_id": str})
    # No result-dependent case selection. These exact six were frozen before demo.
    if not synthetic:
        for scenario in scenarios:
            rows = []
            for basin in cases.basin_id:
                path = output / "basins" / scenario / basin / "predictions.csv"
                if not path.exists():
                    raise FileNotFoundError(f"Missing preselected case data: {path}")
                rows.append(pd.read_csv(path, dtype={"basin_id": str}))
            target_dir = directory / "fixed_six_cases" / scenario
            target_dir.mkdir(parents=True, exist_ok=True)
            series_figures(pd.concat(rows, ignore_index=True), cases, target_dir, synthetic,
                           test_period=get_temporal_split(scenario).test)
    (directory / "CAPTIONS.md").write_text(
        "# Frozen-state probe figures\n\n"
        + ("SYNTHETIC SOFTWARE QA, not research results.\n\n" if synthetic else "")
        + "01/02: Two time directions separately; rows soil moisture (0–1 m) and SWE. "
        "All finite basin gains in the fixed 370-basin cohort are shown, without score-based selection. "
        "01: seven-calendar-day Test endpoints; 02: all original Test peaks. "
        "Gain = 1 − MSE(readout)/MSE(B), from separately refitted seasonal-anomaly probes. "
        "Solid points B+c, open points median of three B+random-state gains, crosses cross-year Train-label mismatch. "
        "Diamonds and bars show basin-equal median and IQR, not confidence intervals. "
        "Linear axes retain every negative and extreme value; source data include undefined scores and support reasons. "
        "Additional explicitly labelled symlog views use a fixed linear core from −0.1 to +0.1, "
        "with logarithmic tails and no value truncation; they alter display only, not scores.\n\n"
        "03: Within-basin Regional-seen minus Local gain; positive values favour Regional-seen. "
        "All valid paired basins shown, diamonds/bars median/IQR. No independence/significance is inferred from the number of dates or events.\n\n"
        "Fixed-six case series retain the original static-selection cases, not the six best full-cohort results. "
        "Reference, meteorological baseline and B+c readouts cover all available Test grid dates; "
        "raw and anomaly tasks separately fitted. SWE shown on log(1+SWE/mm) scale. "
        "These are storage-decoding skills, not flow NSE. Decodability is not evidence by itself of causal use or a complete runoff mechanism.\n",
        encoding="utf-8")
    return directory


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    plot_outputs(parser.parse_args().output_dir)
