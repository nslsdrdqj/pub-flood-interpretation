"""Publication-style event-response probe figures, without refitting readouts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from workflow.paired_attribution_core import atomic_csv
from workflow.plot_state_probe_results import configure, describe, draw_group, limits
from workflow.rain_runoff_probe_core import METHODS, VARIANTS
from workflow.state_probe_core import SEEDS

KEYS = ["scenario", "basin_id", "variant", "population", "role"]
SCENARIOS = {"early_to_late": "Early to late", "late_to_early": "Late to early"}
ROLES = {"regional": "Regional-seen", "local": "Local"}
COLORS = {"regional": "#2868AD", "local": "#A66B32", "control": "#9299A1"}
PANELS = {"rain_free_all": "All snow-free rain events", "rain_free_floods": "Matched flood events",
          "rain_free_c2": "Matched recent precipitation floods"}


def source_tables(metrics, minimum=10):
    if metrics.duplicated(KEYS+["readout"]).any():
        raise ValueError("Duplicate event-response scores")
    wide = metrics.pivot(index=KEYS, columns="readout", values="gain_vs_B").reindex(columns=METHODS)
    head = metrics.pivot(index=KEYS, columns="readout", values="gain_vs_Qpre").reindex(columns=METHODS)
    mse = metrics.pivot(index=KEYS, columns="readout", values="mse").reindex(columns=METHODS)
    count = metrics.pivot(index=KEYS, columns="readout", values="n").reindex(columns=METHODS)
    for name in METHODS:
        finite = wide[name].notna()
        expected = 1-mse.loc[finite, name]/mse.loc[finite, "B"]
        if not np.allclose(wide.loc[finite, name], expected, rtol=1e-8, atol=1e-10):
            raise ValueError("Stored event G disagrees with MSE")
        finite = head[name].notna()
        expected = 1-mse.loc[finite, name]/mse.loc[finite, "B+Qpre"]
        if not np.allclose(head.loc[finite, name], expected, rtol=1e-8, atol=1e-10):
            raise ValueError("Stored Qpre-conditioned G disagrees with MSE")
    eligible = count.min(axis=1).ge(minimum)
    wide, head = wide.where(eligible, np.nan), head.where(eligible, np.nan)
    random_names = [f"B+random_{seed}" for seed in SEEDS]
    random = wide[random_names].median(axis=1).where(wide[random_names].notna().all(axis=1))
    random_q_names = [f"B+Qpre+random_{seed}" for seed in SEEDS]
    random_q = head[random_q_names].median(axis=1).where(head[random_q_names].notna().all(axis=1))
    values = {"Trained": wide["B+c"], "Random": random, "Qpre": wide["B+Qpre"]}
    distribution = pd.concat([value.rename("value").reset_index().assign(method=method)
                              for method, value in values.items()], ignore_index=True)
    differences = {"Without Qpre": wide["B+c"]-random, "With Qpre": head["B+Qpre+c"]-random_q,
                   "Trained minus mismatch": wide["B+c"]-wide["B+c_mismatched"]}
    contrasts = pd.concat([value.rename("value").reset_index().assign(method=method)
                           for method, value in differences.items()], ignore_index=True)
    trained = wide["B+c"].unstack("role")
    models = (trained.regional-trained.local).rename("value").reset_index()
    return distribution, contrasts, models


def make_figure(frame, kind="gain", symlog=True):
    configure()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 472.08/72), squeeze=False)
    fig.subplots_adjust(left=.12, right=.985, bottom=.115, top=.88, hspace=.85, wspace=.42)
    methods = ("Trained", "Random", "Qpre") if kind == "gain" else ("Without Qpre", "With Qpre")
    offsets = (-.25, 0, .25) if kind == "gain" else (-.16, .16)
    for row, (population, title) in enumerate(PANELS.items()):
        for column, (scenario, direction) in enumerate(SCENARIOS.items()):
            ax = axes[row, column]
            part = frame[frame.variant.eq("lh7") & frame.population.eq(population) & frame.scenario.eq(scenario)]
            ax.axhline(0, color="#A3A9B0", linewidth=.6, linestyle=":", zorder=0)
            for x, role in enumerate(ROLES):
                counts = []
                for offset, method in zip(offsets, methods):
                    group = part[part.role.eq(role) & part.method.eq(method)]
                    style = "Trained" if method in ("Trained", "Without Qpre") else ("Random" if method in ("Random", "With Qpre") else "Mismatch")
                    color = COLORS[role] if style == "Trained" else COLORS["control"]
                    counts.append(draw_group(ax, group, x+offset, color, style))
                ax.text(x, 1.025, "n = "+"/".join(map(str, counts)), transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=7, color="black")
            shown = part[part.method.isin(methods)]
            limits(ax, shown.value.to_numpy(float), symlog)
            ax.set_xlim(-.55, 1.55)
            ax.set_xticks([0, 1], list(ROLES.values()))
            ax.set_ylabel(("MSE reduction, G" if kind == "gain" else "Trained minus random G")+(" (symlog)" if symlog else ""), fontsize=7)
            ax.grid(axis="y", color="#E0E5EB", linewidth=.45, zorder=0)
            ax.text(-.01, 1.33, f"({'abcdef'[row*2+column]})", transform=ax.transAxes,
                    fontsize=9, fontweight="bold", color="black", va="baseline")
            ax.text(.095, 1.33, title, transform=ax.transAxes, fontsize=7, color="black", va="baseline")
            ax.text(.095, 1.19, direction, transform=ax.transAxes, fontsize=7, color="black", va="baseline")
    handles = [Line2D([], [], marker="o", color="none", markerfacecolor="black", markeredgecolor="black", markersize=4),
               Line2D([], [], marker="o", color="none", markerfacecolor="none", markeredgecolor=COLORS["control"], markersize=4)]
    labels = ["Trained state", "Random states (3-seed median)"] if kind == "gain" else ["Without Qpre conditioning", "With Qpre conditioning"]
    if kind == "gain":
        handles.append(Line2D([], [], marker="x", color=COLORS["control"], linestyle="none", markersize=4))
        labels.append("Pre-rain Q prediction only")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(.53, .025), fontsize=7)
    return fig


def summarize(output):
    output = Path(output)
    metrics = pd.read_csv(output/"metrics.csv", dtype={"basin_id": str})
    distribution, contrasts, models = source_tables(metrics)
    for name, frame in [("distribution_source", distribution), ("control_differences_source", contrasts), ("model_differences_source", models)]:
        atomic_csv(output/(name+".csv"), frame)
    summaries = []
    for minimum in (2, 10, 20):
        for table, frame in zip(("gain", "controls"), source_tables(metrics, minimum)[:2]):
            summaries.append(describe(frame, ["scenario", "variant", "population", "role", "method"]).assign(table=table, minimum_test_events=minimum))
    atomic_csv(output/"summary.csv", pd.concat(summaries, ignore_index=True))
    figure_dir = output/"figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for number, name, frame, kind in [(1, "event_gain", distribution, "gain"), (2, "training_increment", contrasts, "controls")]:
        for symlog in (False, True):
            fig = make_figure(frame, kind, symlog)
            stem = figure_dir/f"{number:02d}_{name}_both_directions_3x2_{'symlog' if symlog else 'linear_full'}"
            fig.savefig(str(stem)+".png", dpi=600, bbox_inches="tight", pad_inches=.08)
            fig.savefig(str(stem)+".pdf", dpi=600, bbox_inches="tight", pad_inches=.08)
            fig.savefig(str(stem)+".svg", dpi=600, bbox_inches="tight", pad_inches=.08)
            plt.close(fig)
    (output/"CAPTIONS.md").write_text("""# Pre-rain event-response probes

Columns: Early to late / Late to early. Rows: all snow-free rain events;
rain events matching any original flood peak; rain events matching original C2 peaks.
One storm matching several peaks is scored once, not repeated as independent floods.
All eligible events contribute; main panels require >=10 common Test events per basin.
Support sensitivity >=2/20 and every target variant are in summary.csv.

01: G=1-MSE(readout)/MSE(event-weather baseline). Trained and random readouts
receive the same weather plus their frozen pre-rain states. Qpre readout receives
the same weather plus only the original pre-rain Q-head prediction, not the entire
event Q prediction sequence. 02: within-basin trained-minus-random G, before and
after adding Qpre to BOTH trained and random baselines. These are not confidence
intervals or p values and do not prove causal use by the Q head. Their denominators
are different (MSE(B) versus MSE(B+Qpre)); do not interpret their size difference
as the fraction of state information removed by Qpre conditioning.

Dots: every finite basin score; box: median and 25th-75th percentiles; whiskers:
1.5 IQR. n counts basins, not events or random seeds. Negative scores are retained.
Symlog core +/-0.1 is linear; full-linear companions show the same values.
Three random-seed scores must all be finite before their median is used.

Primary label: raw windowed event runoff coefficient (LH, rain end+7 days,
truncated before the next storm). This is not a full recession integral or an
exact rainfall-source fraction. Rain end+3/14 and straight-line baseflow are
prespecified sensitivity variants, not alternative best-of-Test analyses.
Models and original peak classes are unchanged. See PROTOCOL.md for all rules.
""", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    summarize(parser.parse_args().output_dir)
