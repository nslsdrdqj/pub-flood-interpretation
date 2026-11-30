"""Read-only plotting of completed Regional-unseen/Local mechanism-probe scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
import pandas as pd

from workflow.paired_attribution_core import atomic_csv, atomic_json
from workflow.plot_state_probe_results import configure, describe, draw_group, limits

METHODS = ("Trained", "Random", "Mismatch")
ROLES = {"regional": "Regional-unseen", "local": "Local"}
DIRECTIONS = {"early_to_late": "Early to late", "late_to_early": "Late to early"}
COLORS = {"regional": "#2868AD", "local": "#A66B32", "control": "#9299A1"}
PANELS = (
    ("a", "swe_loss_15d", "grid", 0, "Cumulative SWE loss · 7-day grid"),
    ("b", "swe_loss_15d", "peaks", 1, "Snowmelt-dominated floods"),
    ("c", "event_runoff_coefficient", "rain_free_all", 0, "Event runoff coefficient · Rain events"),
    ("d", "event_runoff_coefficient", "rain_free_c2", 2, "Recent precipitation-dominated floods"),
    ("e", "antecedent_wetness", "grid", 0, "Antecedent soil wetness · 7-day grid"),
    ("f", "antecedent_wetness", "peaks", 3, "Excess soil moisture-dominated floods"))


def source_data(physical, event, n_basins):
    for table, keys in [(physical, ["scenario", "basin_id", "target", "population", "event_class", "role"]),
                        (event, ["scenario", "basin_id", "variant", "population", "role"])]:
        if not table.regional_scope.eq("regional-unseen").all():
            raise ValueError("Not a certified unseen result table")
        gains = table.pivot(index=keys, columns="readout", values="gain_vs_B")
        mse = table.pivot(index=keys, columns="readout", values="mse")
        for name in gains:
            good = gains[name].notna()
            np.testing.assert_allclose(gains.loc[good, name], 1-mse.loc[good, name]/mse.loc[good, "B"], rtol=1e-8, atol=1e-10)
    from workflow.unseen_probe_core import score_points

    physical_points = score_points(physical, ["scenario", "basin_id", "target", "population", "event_class", "role"])
    event = event[event.variant.eq("lh7")]
    event_points = score_points(event, ["scenario", "basin_id", "variant", "population", "role"], 10)
    pieces = []
    for panel, target, population, event_class, heading in PANELS:
        if target == "event_runoff_coefficient":
            part = event_points[event_points.population.eq(population)].copy()
        else:
            part = physical_points[physical_points.target.eq(target) & physical_points.population.eq(population) & physical_points.event_class.eq(event_class)].copy()
        part["target"], part["panel"], part["event_class"] = target, panel, event_class
        pieces.append(part)
    frame = pd.concat(pieces, ignore_index=True)
    keys = ["scenario", "basin_id", "panel", "role", "method"]
    if frame.duplicated(keys).any() or len(frame) != n_basins*2*6*2*3:
        raise ValueError("Incomplete/duplicate unseen figure source")
    if np.isinf(frame.value).any():
        raise ValueError("Infinite score; no automatic clipping")
    return frame


def figure(frame, symlog=True, annotation=None):
    configure()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.25), squeeze=False)
    fig.subplots_adjust(left=.12, right=.985, bottom=.115, top=.875, hspace=.80, wspace=.40)
    for ax, (panel, _, _, _, heading) in zip(axes.flat, PANELS):
        part = frame[frame.panel.eq(panel)]
        for direction, (scenario, label) in enumerate(DIRECTIONS.items()):
            ax.text(direction*3+.625, 1.18, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
            for model_index, role in enumerate(ROLES):
                center, counts = direction*3+model_index*1.25, []
                for offset, method in zip((-.24, 0, .24), METHODS):
                    select = part[part.scenario.eq(scenario) & part.role.eq(role) & part.method.eq(method)]
                    counts.append(draw_group(ax, select, center+offset, COLORS[role] if method == "Trained" else COLORS["control"], method))
                n = str(counts[0]) if len(set(counts)) == 1 else "/".join(map(str, counts))
                ax.text(center, 1.025, "n = "+n, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
        limits(ax, part.value, symlog)
        ax.axhline(0, color="#A3A9B0", linewidth=.6, linestyle=":", zorder=0)
        ax.set_xticks([0, 1.25, 3, 4.25], [*ROLES.values(), *ROLES.values()])
        ax.set_xlim(-.55, 4.80)
        ax.set_ylabel("MSE reduction, G"+(" (symlog)" if symlog else ""), fontsize=7)
        ax.text(-.01, 1.38, f"({panel})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
        ax.text(.10, 1.38, heading, transform=ax.transAxes, fontsize=9, va="bottom")
        ax.spines["left"].set_color("#737E8A")
        ax.spines["bottom"].set_color("#737E8A")
        ax.tick_params(width=.7, length=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E7ED", linewidth=.5)
    handles = [Line2D([], [], marker="o", color="none", markerfacecolor="black", markeredgecolor="black", markersize=4),
        Line2D([], [], marker="o", color="none", markerfacecolor="none", markeredgecolor=COLORS["control"], markersize=4),
        Line2D([], [], marker="x", color=COLORS["control"], linestyle="none", markersize=4)]
    fig.legend(handles, ["Trained state", "Random states (3-seed median)", "Cross-year mismatch"],
        loc="lower center", ncol=3, bbox_to_anchor=(.54, .025), fontsize=7, columnspacing=1.1)
    if annotation:
        fig.text(.5, .985, annotation, ha="center", va="top", fontsize=9, fontweight="bold")
    return fig


def check_figure(fig, frame):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Locators also create labels outside view limits; matplotlib does not draw
    # those labels. Do not mistake an undrawn tick for an actual text collision.
    undrawn = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not low <= tick.get_loc() <= high:
                    undrawn.update((tick.label1, tick.label2))
    texts = [t for t in fig.findobj(Text) if t not in undrawn and t.get_visible() and t.get_text().strip()]
    if not {t.get_fontsize() for t in texts}.issubset({7., 9.}):
        raise ValueError("Unexpected font size")
    for i, text in enumerate(texts):
        a = text.get_window_extent(renderer)
        if a.x0 < fig.bbox.x0 or a.x1 > fig.bbox.x1 or a.y0 < fig.bbox.y0 or a.y1 > fig.bbox.y1:
            raise ValueError("Clipped text: "+text.get_text())
        if any(a.overlaps(other.get_window_extent(renderer)) for other in texts[i+1:]):
            raise ValueError("Overlapping text near "+text.get_text())
    rows = []
    for ax, (panel, *_) in zip(fig.axes, PANELS):
        values = frame.loc[frame.panel.eq(panel), "value"].to_numpy(float)
        values = values[np.isfinite(values)]
        count = sum(len(c.get_offsets()) for c in ax.collections)
        assert count == len(values)
        assert not len(values) or (ax.get_ylim()[0] < values.min() and ax.get_ylim()[1] > values.max())
        rows.append(dict(panel=panel, n_points=count, no_point_clipping=True))
    return dict(no_text_overlap=True, no_text_clipping=True, font_sizes_pt=[7, 9], panels=rows)


def plot_results(output):
    output = Path(output)
    config = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    if config.get("synthetic") or config["protocol"]["regional_scope"] != "regional-unseen":
        raise ValueError("Need real, explicitly scoped unseen results")
    physical = pd.read_csv(output / "physical_metrics.csv", dtype={"basin_id": str})
    event = pd.read_csv(output / "event_metrics.csv", dtype={"basin_id": str})
    frame = source_data(physical, event, len(config["protocol"]["selected_basins"]))
    atomic_csv(output / "source_data.csv", frame)
    groups = ["scenario", "panel", "target", "population", "event_class", "role"]
    atomic_csv(output / "summary.csv", describe(frame, groups+["method"]))
    paired = frame.pivot(index=groups+["basin_id"], columns="method", values="value")
    contrasts = pd.concat([(paired.Trained-paired[name]).rename("value").reset_index().assign(
        comparison="Trained minus "+name.lower()) for name in ("Random", "Mismatch")], ignore_index=True)
    atomic_csv(output / "paired_control_differences.csv", contrasts)
    atomic_csv(output / "paired_summary.csv", describe(contrasts, groups+["comparison"]))
    figures, qa = output / "figures", {}
    figures.mkdir(exist_ok=True)
    for symlog in (True, False):
        annotation = f"SOFTWARE SMOKE ONLY · {len(config['protocol']['selected_basins'])} basins" if config["protocol"]["smoke_basins"] else None
        fig = figure(frame, symlog, annotation)
        name = "unseen_mechanism_both_directions_3x2_"+("symlog" if symlog else "linear_full")
        qa[name] = check_figure(fig, frame)
        fig.savefig(figures / f"{name}.png", dpi=600, facecolor="white")
        fig.savefig(figures / f"{name}.pdf", dpi=600, facecolor="white")
        fig.savefig(figures / f"{name}.svg", dpi=600, facecolor="white")
        plt.close(fig)
    atomic_json(output / "figure_qa.json", qa)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot_results(parser.parse_args().output)
