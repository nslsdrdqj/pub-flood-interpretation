"""Plot a small subset of state-probe outputs.

No synthetic generator is present in this production plotting entry point.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

COLORS = {"regional": "#2d63a6", "local": "#ae743c", "reference": "#343c45", "control": "#9299a1"}
ROLES = {"regional": "Regional-seen", "local": "Local"}
TARGETS = {"soil": "Soil moisture (0–1 m)", "swe_log": "Snow water equivalent"}


def configure():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.titlesize": 7, "axes.titleweight": "normal", "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black", "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
        "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False, "savefig.dpi": 600})


def label(ax, letter, title):
    ax.text(0, 1.10, f"({letter})", transform=ax.transAxes, fontsize=9, weight="bold", va="bottom")
    ax.text(.12, 1.10, title, transform=ax.transAxes, fontsize=7, va="bottom")
    ax.tick_params(width=.65, length=3)
    ax.yaxis.set_major_locator(MaxNLocator(4))


def save(fig, stem, synthetic=False):
    if synthetic:
        # Test-only visual QA is visibly distinct from real results.
        fig.text(.5, .995, "SYNTHETIC SOFTWARE TEST · NOT RESEARCH RESULTS", ha="center", va="top", fontsize=7)
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def gain_figure(metrics, directory, synthetic):
    # Primary comparison: independently refitted anomaly task; all basins retained.
    data = metrics[metrics.task.eq("anomaly") & metrics.continuity.eq("all_windows")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2047244, 5.5118110))  # 183 x 140 mm
    fig.subplots_adjust(left=.10, right=.98, bottom=.15, top=.91, hspace=.65, wspace=.38)
    for i, target in enumerate(TARGETS):
        for j, population in enumerate(("grid", "peaks")):
            ax = axes[i, j]
            subset = data[data.target.eq(target) & data.population.eq(population)]
            label(ax, "abcd"[i*2+j], f"{TARGETS[target]} · {'7-day grid' if j == 0 else 'All flood peaks'}")
            ax.axhline(0, color="#a3a9b0", lw=.6, ls=":", zorder=0)
            common_ids = sorted(subset.basin_id.unique())
            offsets = dict(zip(common_ids, np.linspace(-.13, .13, len(common_ids))))
            for x, role in enumerate(ROLES):
                group = subset[subset.role.eq(role)]
                trained = group[group.readout.eq("B+c")].set_index("basin_id").gain_vs_B
                random = group[group.readout.str.startswith("B+random_")].groupby("basin_id").gain_vs_B.median()
                mismatch = group[group.readout.eq("B+c_mismatched")].set_index("basin_id").gain_vs_B
                for basin in common_ids:
                    dx = offsets[basin]
                    t, r = trained.get(basin, np.nan), random.get(basin, np.nan)
                    m = mismatch.get(basin, np.nan)
                    if np.isfinite(t) and np.isfinite(r):
                        ax.plot([x+dx, x+dx], [r, t], color="#c7cbd0", lw=.65, zorder=1)
                    ax.scatter([x+dx], [t], c=COLORS[role], s=17, zorder=3)
                    ax.scatter([x+dx], [r], facecolors="white", edgecolors=COLORS["control"], s=17, linewidths=.65, zorder=2)
                    ax.scatter([x+dx], [m], c=COLORS["control"], s=17, marker="x", linewidths=.65, zorder=2)
                finite = trained.dropna()
                if len(finite):
                    lo, med, hi = finite.quantile([.25, .5, .75])
                    ax.errorbar(x+.23, med, yerr=[[med-lo], [hi-med]], fmt="D", color=COLORS[role],
                                markersize=4, elinewidth=1.5, capsize=0, zorder=4)
                ax.text(x, .97, f"n = {len(finite)}", ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=7)
            ax.set_xticks([0, 1], list(ROLES.values()))
            ax.set_xlim(-.4, 1.45)
            ax.margins(y=.22)
            ax.set_ylabel("MSE reduction relative to baseline")
        limits = [axes[i, j].get_ylim() for j in (0, 1)]
        for ax in axes[i]:
            ax.set_ylim(min(x[0] for x in limits), max(x[1] for x in limits))
    handles = [Line2D([], [], marker="o", ls="", color=COLORS["reference"], label="Trained state"),
               Line2D([], [], marker="o", ls="", markerfacecolor="white", color=COLORS["control"], label="Random states (3-seed median)"),
               Line2D([], [], marker="x", ls="", color=COLORS["control"], label="Cross-year mismatch"),
               Line2D([], [], marker="D", ls="-", color=COLORS["reference"], label="Basin median and IQR")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .01), ncol=2, columnspacing=1.5)
    save(fig, directory / "01_anomaly_probe_gain", synthetic)


def series_figures(predictions, selected, directory, synthetic, test_period=None):
    data = predictions[predictions.grid.eq(True)]
    data = data.copy()
    data["date"] = pd.to_datetime(data.date)
    for target in TARGETS:
        for task in ("raw", "anomaly"):
            fig, axes = plt.subplots(3, 2, figsize=(7.2047244, 6.0236220))  # 183 x 153 mm
            fig.subplots_adjust(left=.10, right=.98, bottom=.12, top=.93, hspace=.66, wspace=.34)
            for i, (_, basin) in enumerate(selected.iterrows()):
                ax = axes.flat[i]
                label(ax, "abcdef"[i], f"{basin.basin_id} · {basin.stratum.replace('_', ' ')}")
                subset = data[data.basin_id.eq(basin.basin_id) & data.target.eq(target) & data.task.eq(task)]
                # Display all Test grid dates. Raw SWE stays on the declared log scale.
                reference = subset[subset.role.eq("regional") & subset.readout.eq("B+c")]
                if reference.empty:
                    ax.text(.5, .5, "Train support insufficient", ha="center", transform=ax.transAxes, fontsize=7)
                else:
                    ax.plot(reference.date, reference.reference, color=COLORS["reference"], lw=.8, label="Physical reference")
                    baseline = subset[subset.role.eq("regional") & subset.readout.eq("B")]
                    ax.plot(baseline.date, baseline.prediction, color=COLORS["control"], lw=.65, ls="--", label="Meteorological baseline")
                    for role in ROLES:
                        rows = subset[subset.role.eq(role) & subset.readout.eq("B+c")]
                        ax.plot(rows.date, rows.prediction, color=COLORS[role], lw=.75, alpha=.85, label=ROLES[role])
                ylabel = "Soil moisture (m³/m³)" if target == "soil" else "log(1 + SWE/mm)"
                ax.set_ylabel(("Anomaly in " + ylabel[0].lower() + ylabel[1:]) if task == "anomaly" else ylabel)
                if task == "anomaly":
                    ax.axhline(0, color="#b6bcc1", lw=.5, ls=":")
                ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(5))
                ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
                start = "1995-10-01" if test_period is None else test_period.start
                end = "2010-09-30" if test_period is None else test_period.end
                ax.set_xlim(pd.Timestamp(start), pd.Timestamp(end))
                if i >= 4:
                    ax.set_xlabel("Year")
            handles = [Line2D([], [], color=COLORS["reference"], lw=.8, label="Physical reference"),
                       Line2D([], [], color=COLORS["control"], lw=.65, ls="--", label="Meteorological baseline"),
                       *[Line2D([], [], color=COLORS[r], lw=.8, label=ROLES[r]) for r in ROLES]]
            fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(.5, .01))
            save(fig, directory / f"02_{target}_{task}_test_series", synthetic)


def plot_outputs(output):
    output = Path(output)
    config = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    synthetic = bool(config.get("synthetic", False))
    metrics = pd.read_csv(output / "metrics.csv", dtype={"basin_id": str})
    predictions = pd.read_csv(output / "predictions.csv", dtype={"basin_id": str})
    selected = pd.read_csv(output / "selected_basins.csv", dtype={"basin_id": str})
    if len(selected) != 6:
        raise ValueError("Expected six fixed demo basins")
    configure()
    directory = output / ("synthetic_qa_figures" if synthetic else "figures")
    directory.mkdir(parents=True, exist_ok=True)
    gain_figure(metrics, directory, synthetic)
    series_figures(predictions, selected, directory, synthetic)
    (directory / "CAPTIONS.md").write_text(
        "# Probe demo figure captions\n\n"
        + ("SYNTHETIC SOFTWARE TEST ONLY. These are not hydrological results.\n\n" if synthetic else "")
        + "01: Frozen-cell-state probes in six statically preselected basins, Early→Late. "
        "Each point is one basin; lines pair its trained and median random-state gain. "
        "Solid circles: B+c; open circles: median of three B+random-c controls; crosses: B+c trained with same-season cross-year mismatched labels. "
        "Diamonds and vertical bars: trained-state basin median and 25th–75th percentiles, not confidence intervals. "
        "Gain = 1 − MSE(readout)/MSE(B), for separately refitted seasonal-anomaly tasks. "
        "Seven-calendar-day Test grids and all original selected-basin Test peaks are evaluated separately. "
        "Undefined gains remain in source tables. Six basins do not support nationwide inference.\n\n"
        "02: All six preselected basins, all valid Test grid endpoints, without selecting favourable years or basins. "
        "Physical reference, simple seasonal/P–T baseline B and B+c readouts; raw and seasonal-anomaly tasks are independently fitted. "
        "SWE uses log(1 + SWE/mm) in both fitting and plotted values. Missing values are not interpolated. "
        "A decoding result supports concurrent storage-related information, not causal use, mass conservation or identification of a runoff law.\n",
        encoding="utf-8")
    return directory


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    plot_outputs(parser.parse_args().output_dir)
