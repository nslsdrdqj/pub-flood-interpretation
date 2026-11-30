#!/usr/bin/env python
"""Plot the spatial distribution and silhouette comparison for merged k=3.

The merged three-class partition is defined from the Regional k=4 solution:
  mixed long-memory       = old C2
  short-term precipitation = old C1 + old C3
  two-day lag             = old C4

All maps combine both temporal-transfer scenarios. Marker area represents the
total number of flood events available for a basin; colour represents the
within-basin proportion assigned to the displayed class.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapefile
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.ticker import PercentFormatter


CONUS_LON = (-125.0, -66.0)
CONUS_LAT = (24.0, 50.0)
SKIP_STATES = {"Alaska", "Hawaii", "Puerto Rico"}

CLASS_ORDER = ["mixed", "short_precip", "two_day_lag"]
CLASS_LABELS = {
    "mixed": "Mixed long-memory response",
    "short_precip": "Short-term precipitation response",
    "two_day_lag": "Two-day-lag response",
}
OLD_TO_NEW = {1: "short_precip", 2: "mixed", 3: "short_precip", 4: "two_day_lag"}


def sequential_cmap(name: str, rgb_dark_to_light: list[tuple[int, int, int]]):
    colors = [tuple(channel / 255 for channel in rgb) for rgb in rgb_dark_to_light]
    return mcolors.LinearSegmentedColormap.from_list(name, colors[::-1])


# Exact colour families used in the supplied reference map: white-to-red/brown,
# white-to-blue, and white-to-green.
CLASS_CMAPS = {
    "mixed": sequential_cmap(
        "mixed_red_brown",
        [(129, 26, 33), (177, 35, 44), (205, 96, 45), (211, 150, 56), (210, 198, 139), (255, 255, 255)],
    ),
    "short_precip": sequential_cmap(
        "short_precip_blue",
        [(41, 58, 105), (39, 82, 146), (80, 141, 186), (133, 182, 209), (178, 200, 211), (255, 255, 255)],
    ),
    "two_day_lag": sequential_cmap(
        "two_day_lag_green",
        [(13, 75, 41), (13, 110, 33), (35, 142, 45), (88, 162, 86), (150, 186, 147), (255, 255, 255)],
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-zip", type=Path, required=True)
    parser.add_argument("--coordinates", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--merge-silhouette", type=Path, required=True)
    parser.add_argument("--resampling", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.transparent": False,
        }
    )


def read_assignments(results_zip: Path) -> pd.DataFrame:
    with zipfile.ZipFile(results_zip) as archive:
        member = "formal/regional/k04/assignments.csv"
        if member not in archive.namelist():
            raise FileNotFoundError(f"Missing {member} in {results_zip}")
        frame = pd.read_csv(archive.open(member), dtype={"basin_id": str})
    required = {"event_id", "basin_id", "scenario", "cluster"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Assignments are missing columns: {sorted(missing)}")
    if frame["event_id"].duplicated().any():
        raise ValueError("Event IDs are not unique")
    frame["basin_id"] = frame["basin_id"].str.zfill(8)
    frame["cluster"] = pd.to_numeric(frame["cluster"], errors="raise").astype(int)
    unexpected = set(frame["cluster"]).difference(OLD_TO_NEW)
    if unexpected:
        raise ValueError(f"Unexpected k=4 labels: {sorted(unexpected)}")
    frame["merged_class"] = frame["cluster"].map(OLD_TO_NEW)
    return frame


def build_basin_summary(assignments: pd.DataFrame, coordinates_path: Path) -> pd.DataFrame:
    counts = pd.crosstab(assignments["basin_id"], assignments["merged_class"])
    counts = counts.reindex(columns=CLASS_ORDER, fill_value=0)
    counts.columns = [f"n_{name}" for name in counts.columns]
    counts["n_total"] = counts.sum(axis=1)
    for name in CLASS_ORDER:
        counts[f"proportion_{name}"] = counts[f"n_{name}"] / counts["n_total"]

    coords = pd.read_csv(coordinates_path, dtype={"basin_id": str})
    required = {"basin_id", "gauge_lon", "gauge_lat"}
    missing = required.difference(coords.columns)
    if missing:
        raise ValueError(f"Coordinate table is missing columns: {sorted(missing)}")
    coords = coords[list(required)].copy()
    coords["basin_id"] = coords["basin_id"].str.zfill(8)
    if coords["basin_id"].duplicated().any():
        raise ValueError("Coordinate table contains duplicate basin IDs")
    summary = counts.reset_index().merge(coords, on="basin_id", how="left", validate="one_to_one")
    missing_coords = summary[["gauge_lon", "gauge_lat"]].isna().any(axis=1)
    if missing_coords.any():
        ids = summary.loc[missing_coords, "basin_id"].tolist()
        raise ValueError(f"Missing coordinates for {len(ids)} basins: {ids[:5]}")
    outside = ~summary["gauge_lon"].between(*CONUS_LON) | ~summary["gauge_lat"].between(*CONUS_LAT)
    if outside.any():
        raise ValueError(f"{int(outside.sum())} basins fall outside the CONUS map extent")
    return summary.sort_values("basin_id").reset_index(drop=True)


def load_states(states_path: Path) -> list:
    reader = shapefile.Reader(str(states_path))
    fields = [field[0] for field in reader.fields[1:]]
    name_index = fields.index("NAME")
    return [
        reader.shape(index)
        for index, record in enumerate(reader.records())
        if str(record[name_index]) not in SKIP_STATES
    ]


def draw_states(ax: plt.Axes, states: list) -> None:
    for state in states:
        points = list(state.points)
        parts = list(state.parts) + [len(points)]
        for start, stop in zip(parts[:-1], parts[1:]):
            ax.add_patch(
                Polygon(
                    points[start:stop],
                    closed=True,
                    facecolor="#F3F4F5",
                    edgecolor="#9AA0A8",
                    linewidth=0.42,
                    zorder=1,
                )
            )


def marker_area(n_events: np.ndarray | float) -> np.ndarray:
    return 10.0 + 0.55 * np.asarray(n_events, dtype=float)


def save_all(fig: plt.Figure, stem: Path, *, dark: bool = False) -> None:
    facecolor = "#2B303B" if dark else "white"
    fig.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor=facecolor)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor=facecolor)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor=facecolor)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor=facecolor)


def plot_spatial(summary: pd.DataFrame, states: list, output_dir: Path) -> None:
    background = "#FFFFFF"
    text = "#22262C"
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 9.15), facecolor=background)
    letters = ["a", "b", "c"]
    total_events = int(summary["n_total"].sum())

    for ax, class_name, letter in zip(axes, CLASS_ORDER, letters):
        ax.set_facecolor(background)
        draw_states(ax, states)
        values = summary[f"proportion_{class_name}"]
        scatter = ax.scatter(
            summary["gauge_lon"],
            summary["gauge_lat"],
            c=values,
            cmap=CLASS_CMAPS[class_name],
            vmin=0,
            vmax=1,
            s=marker_area(summary["n_total"]),
            edgecolor="#68717C",
            linewidth=0.34,
            alpha=0.96,
            zorder=3,
        )
        ax.set_xlim(*CONUS_LON)
        ax.set_ylim(*CONUS_LAT)
        ax.set_aspect(1.25)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#7D848D")
            spine.set_linewidth(0.65)

        class_events = int(summary[f"n_{class_name}"].sum())
        overall = class_events / total_events
        ax.set_title(
            f"({letter}) {CLASS_LABELS[class_name]}  |  "
            f"{class_events:,} events ({overall:.1%})",
            loc="left",
            fontsize=9.2,
            fontweight="bold",
            color=text,
            pad=5,
        )
        cbar = fig.colorbar(scatter, ax=ax, fraction=0.024, pad=0.018, aspect=22)
        cbar.set_label("Within-basin proportion", color=text, fontsize=7.5, labelpad=5)
        cbar.set_ticks([0, 0.5, 1])
        cbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        cbar.ax.tick_params(colors=text, labelsize=7, length=2)
        cbar.outline.set_edgecolor("#7D848D")

    size_values = [50, 100, 150, 200]
    size_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none",
            markersize=np.sqrt(marker_area(value)),
            markerfacecolor="#A6ADB7", markeredgecolor="#59616B",
            markeredgewidth=0.35, label=str(value),
        )
        for value in size_values
    ]
    legend = axes[0].legend(
        handles=size_handles,
        title="Flood events per basin",
        loc="lower left",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.006, 0.01),
        handletextpad=0.35,
        columnspacing=0.9,
        fontsize=6.5,
        title_fontsize=7,
    )
    plt.setp(legend.get_texts(), color=text)
    legend.get_title().set_color(text)
    fig.suptitle(
        "Spatial distribution of the silhouette-guided three-class flood-response partition",
        color=text,
        fontsize=11,
        fontweight="bold",
        y=0.992,
    )
    fig.text(
        0.5,
        0.006,
        f"Both temporal-transfer directions combined · {len(summary)} basins · {total_events:,} events",
        ha="center",
        va="bottom",
        color="#4A5058",
        fontsize=7,
    )
    # Reserve a clear title band so the figure title and panel (a) title do not
    # visually merge at final journal size.
    fig.subplots_adjust(left=0.035, right=0.92, top=0.942, bottom=0.032, hspace=0.11)
    save_all(fig, output_dir / "merged_k3_spatial_distribution", dark=False)
    plt.close(fig)


def silhouette_summary(merge_path: Path, resampling_path: Path) -> pd.DataFrame:
    merge = pd.read_csv(merge_path)
    lookups = {
        "Direct k=3": (merge["partition"] == "fitted_k3"),
        "Direct k=4": (merge["partition"] == "fitted_k4"),
        "Merged k=3": (
            (merge["partition"] == "posthoc_k4_to_k3")
            & (merge["merged_k4_clusters"] == "C1+C3")
        ),
    }
    point = {}
    for label, mask in lookups.items():
        selected = merge.loc[mask, "silhouette_score_dtw"]
        if len(selected) != 1:
            raise ValueError(f"Could not uniquely identify silhouette value for {label}")
        point[label] = float(selected.iloc[0])

    resampling = pd.read_csv(resampling_path)
    columns = {"Direct k=3": "fitted_k3", "Direct k=4": "fitted_k4", "Merged k=3": "merged_k3"}
    rows = []
    for label, column in columns.items():
        values = pd.to_numeric(resampling[column], errors="raise").to_numpy()
        rows.append(
            {
                "partition": label,
                "silhouette_score_dtw": point[label],
                "resample_mean": float(values.mean()),
                "resample_q025": float(np.quantile(values, 0.025)),
                "resample_q975": float(np.quantile(values, 0.975)),
                "n_resamples": int(len(values)),
                "resample_fraction": 0.8,
            }
        )
    return pd.DataFrame(rows)


def plot_silhouette(summary: pd.DataFrame, output_dir: Path) -> None:
    colors = ["#9AA1AA", "#5E81AC", "#B64A3A"]
    values = summary["silhouette_score_dtw"].to_numpy()
    low = summary["resample_q025"].to_numpy()
    high = summary["resample_q975"].to_numpy()
    yerr = np.vstack([values - low, high - values])

    fig, ax = plt.subplots(figsize=(4.5, 3.35))
    x = np.arange(len(summary))
    bars = ax.bar(
        x,
        values,
        width=0.64,
        color=colors,
        edgecolor="#30343B",
        linewidth=0.55,
        yerr=yerr,
        capsize=3,
        error_kw={"elinewidth": 0.8, "capthick": 0.8, "ecolor": "#30343B"},
    )
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.007,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(summary["partition"])
    ax.set_ylabel("DTW silhouette coefficient")
    ax.set_ylim(0, 0.36)
    ax.set_yticks(np.arange(0, 0.37, 0.05))
    ax.grid(axis="y", color="#D7D9DD", linewidth=0.55, alpha=0.75)
    ax.set_axisbelow(True)
    ax.set_title("Partition quality", fontsize=10, fontweight="bold", pad=7)
    ax.text(
        0.5,
        -0.19,
        "Bars: fixed 1,000-event sample; error bars: 2.5–97.5% across\n"
        "200 stratified 80% resamples of the same sample",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.5,
        color="#4A4F57",
    )
    fig.subplots_adjust(left=0.16, right=0.98, top=0.89, bottom=0.26)
    save_all(fig, output_dir / "silhouette_partition_comparison")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    configure_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    assignments = read_assignments(args.results_zip)
    basin_summary = build_basin_summary(assignments, args.coordinates)
    states = load_states(args.states)
    silhouettes = silhouette_summary(args.merge_silhouette, args.resampling)

    plot_spatial(basin_summary, states, args.output_dir)
    plot_silhouette(silhouettes, args.output_dir)

    assignments_out = assignments.copy()
    assignments_out["original_k4_cluster"] = assignments_out.pop("cluster")
    assignments_out.to_csv(args.output_dir / "merged_k3_event_assignments.csv", index=False)
    basin_summary.to_csv(args.output_dir / "merged_k3_basin_spatial_source_data.csv", index=False)
    silhouettes.to_csv(args.output_dir / "silhouette_partition_comparison_source_data.csv", index=False)

    class_totals = {
        name: int((assignments["merged_class"] == name).sum()) for name in CLASS_ORDER
    }
    qa = {
        "core_conclusion": (
            "The silhouette-guided merged k=3 partition separates mixed long-memory, "
            "short-term precipitation, and two-day-lag flood-response regimes and has "
            "a higher sampled DTW silhouette than direct k=3 and direct k=4."
        ),
        "figure_archetype": "spatial image plate plus quantitative validation",
        "backend": "Python/matplotlib",
        "n_events": int(len(assignments)),
        "n_basins": int(assignments["basin_id"].nunique()),
        "scenarios": sorted(assignments["scenario"].unique().tolist()),
        "class_mapping": {
            "mixed": [2],
            "short_precip": [1, 3],
            "two_day_lag": [4],
        },
        "class_event_counts": class_totals,
        "marker_encoding": "area encodes total flood-event count per basin across both scenarios",
        "colour_encoding": "within-basin class proportion, fixed 0 to 1 in all panels",
        "background": "white; light-grey state polygons; grey marker outlines preserve zero-share visibility",
        "silhouette_sample_size": 1000,
        "silhouette_resampling": "200 stratified 80% resamples of the fixed sample",
        "missing_coordinates": 0,
        "excluded_events": 0,
        "exports": ["png", "svg", "pdf", "tiff"],
    }
    (args.output_dir / "figure_qa.json").write_text(
        json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(qa, indent=2, ensure_ascii=False))
    print(f"Outputs: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
