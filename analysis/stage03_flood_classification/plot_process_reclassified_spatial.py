#!/usr/bin/env python
"""Map the spatial distribution of the process-reclassified three classes.

Marker area encodes the total number of flood events available for each basin
across both temporal-transfer directions. Colour encodes the within-basin
proportion assigned to the displayed class. All 46,440 events and 370 basins
are retained.
"""

from __future__ import annotations

import argparse
import json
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


EXPECTED_EVENTS = 46_440
EXPECTED_BASINS = 370
CONUS_LON = (-125.0, -66.0)
CONUS_LAT = (24.0, 50.0)
SKIP_STATES = {"Alaska", "Hawaii", "Puerto Rico"}
CLASS_ORDER = (1, 2, 3)
CLASS_NAMES = {
    1: "Snowmelt-dominated floods",
    2: "Precipitation-dominated floods",
    3: "Soil-moisture-dominated floods",
}
EXPECTED_CLASS_COUNTS = {1: 6650, 2: 30328, 3: 9462}


def sequential_cmap(name: str, dark_to_light: list[tuple[int, int, int]]):
    colors = [tuple(channel / 255 for channel in rgb) for rgb in dark_to_light]
    return mcolors.LinearSegmentedColormap.from_list(name, colors[::-1])


CLASS_CMAPS = {
    1: sequential_cmap(
        "snow_red_brown",
        [(129, 26, 33), (177, 35, 44), (205, 96, 45), (211, 150, 56), (210, 198, 139), (255, 255, 255)],
    ),
    2: mcolors.LinearSegmentedColormap.from_list(
        "precip_reference_palette",
        [
            (0.000, "#FFFFFF"),
            (0.001, "#FCFED3"),
            (0.120, "#F0F9B8"),
            (0.250, "#D2EDB3"),
            (0.400, "#97DBBE"),
            (0.550, "#52BCC2"),
            (0.700, "#269AC1"),
            (0.850, "#216AAE"),
            (1.000, "#1C3478"),
        ],
    ),
    3: sequential_cmap(
        "soil_lag_green",
        [(13, 75, 41), (13, 110, 33), (35, 142, 45), (88, 162, 86), (150, 186, 147), (255, 255, 255)],
    ),
}

PALETTE_OPTIONS = {
    "warm_green": {
        1: [
            (0.000, "#FFFFFF"), (0.001, "#FFF7E8"), (0.120, "#FBE9CC"),
            (0.250, "#F8C99E"), (0.500, "#E7866B"), (0.750, "#C33E49"),
            (1.000, "#79233F"),
        ],
        3: [
            (0.000, "#FFFFFF"), (0.001, "#F5F8E6"), (0.120, "#E7F0C7"),
            (0.250, "#B8D8A5"), (0.500, "#70B685"), (0.750, "#278767"),
            (1.000, "#145646"),
        ],
    },
    "violet_earth": {
        1: [
            (0.000, "#FFFFFF"), (0.001, "#F9F4FB"), (0.120, "#EDDEF4"),
            (0.250, "#D8B9E5"), (0.500, "#AF7BC7"), (0.750, "#794A9D"),
            (1.000, "#4B286B"),
        ],
        3: [
            (0.000, "#FFFFFF"), (0.001, "#FBF7EC"), (0.120, "#F3E7C5"),
            (0.250, "#DFC88B"), (0.500, "#BE965D"), (0.750, "#916239"),
            (1.000, "#63412D"),
        ],
    },
}

# Colours sampled from the user-provided soil-water reference strip. The exact
# zero point is white, matching the other two panels' no-event convention.
SOIL_REFERENCE_ANCHORS = [
    (0.000, "#FFFFFF"), (0.001, "#F4FFFF"), (0.120, "#D8EFEC"),
    (0.250, "#B4E3DC"), (0.400, "#7ECCC0"), (0.550, "#45A49B"),
    (0.700, "#1A7E76"), (0.850, "#015B51"), (1.000, "#003D31"),
]
PALETTE_OPTIONS["warm_snow_soil_reference"] = {
    1: PALETTE_OPTIONS["warm_green"][1],
    3: SOIL_REFERENCE_ANCHORS,
}
PALETTE_OPTIONS["violet_snow_soil_reference"] = {
    1: PALETTE_OPTIONS["violet_earth"][1],
    3: SOIL_REFERENCE_ANCHORS,
}
PALETTE_OPTIONS["all_reference"] = {
    1: [
        (0.000, "#FFFFFF"), (0.001, "#DCEFF3"), (0.120, "#AED5E9"),
        (0.250, "#81BAE9"), (0.400, "#7092E3"), (0.550, "#7D64CB"),
        (0.700, "#733A97"), (0.850, "#661963"), (1.000, "#3E1321"),
    ],
    3: SOIL_REFERENCE_ANCHORS,
}


def class_cmaps(option: str) -> dict[int, mcolors.Colormap]:
    if option == "current":
        return CLASS_CMAPS
    return {
        **CLASS_CMAPS,
        **{
            cluster: mcolors.LinearSegmentedColormap.from_list(
                f"{option}_c{cluster}", anchors
            )
            for cluster, anchors in PALETTE_OPTIONS[option].items()
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--coordinates", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--palette-option",
        choices=["current", *PALETTE_OPTIONS],
        default="current",
    )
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


def read_assignments(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"basin_id": str})
    required = {"event_id", "basin_id", "scenario", "new_class"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Assignments are missing columns: {sorted(missing)}")
    frame["basin_id"] = frame["basin_id"].str.zfill(8)
    frame["new_class"] = pd.to_numeric(frame["new_class"], errors="raise").astype(int)
    if frame["event_id"].duplicated().any():
        raise ValueError("Event IDs are not unique")
    if len(frame) != EXPECTED_EVENTS or frame["basin_id"].nunique() != EXPECTED_BASINS:
        raise ValueError("Expected 46,440 events from 370 basins")
    unexpected = set(frame["new_class"]).difference(CLASS_ORDER)
    if unexpected:
        raise ValueError(f"Unexpected class labels: {sorted(unexpected)}")
    actual = frame["new_class"].value_counts().sort_index().to_dict()
    if actual != EXPECTED_CLASS_COUNTS:
        raise ValueError(f"Unexpected class counts: {actual}; expected {EXPECTED_CLASS_COUNTS}")
    return frame


def build_basin_summary(assignments: pd.DataFrame, coordinates_path: Path) -> pd.DataFrame:
    counts = pd.crosstab(assignments["basin_id"], assignments["new_class"])
    counts = counts.reindex(columns=CLASS_ORDER, fill_value=0)
    counts.columns = [f"n_c{cluster}" for cluster in counts.columns]
    counts["n_total"] = counts.sum(axis=1)
    for cluster in CLASS_ORDER:
        counts[f"proportion_c{cluster}"] = counts[f"n_c{cluster}"] / counts["n_total"]
    if not np.allclose(
        counts[[f"proportion_c{cluster}" for cluster in CLASS_ORDER]].sum(axis=1),
        1.0,
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Within-basin class proportions do not sum to one")

    coordinates = pd.read_csv(coordinates_path, dtype={"basin_id": str})
    required = {"basin_id", "gauge_lon", "gauge_lat"}
    missing = required.difference(coordinates.columns)
    if missing:
        raise ValueError(f"Coordinate table is missing columns: {sorted(missing)}")
    coordinates = coordinates[["basin_id", "gauge_lon", "gauge_lat"]].copy()
    coordinates["basin_id"] = coordinates["basin_id"].str.zfill(8)
    if coordinates["basin_id"].duplicated().any():
        raise ValueError("Coordinate table contains duplicate basin IDs")

    summary = counts.reset_index().merge(
        coordinates, on="basin_id", how="left", validate="one_to_one"
    )
    missing_coordinates = summary[["gauge_lon", "gauge_lat"]].isna().any(axis=1)
    if missing_coordinates.any():
        ids = summary.loc[missing_coordinates, "basin_id"].tolist()
        raise ValueError(f"Missing coordinates for {len(ids)} basins: {ids[:5]}")
    outside = ~summary["gauge_lon"].between(*CONUS_LON) | ~summary["gauge_lat"].between(*CONUS_LAT)
    if outside.any():
        raise ValueError(f"{int(outside.sum())} basins fall outside the CONUS extent")
    return summary.sort_values("basin_id").reset_index(drop=True)


def load_states(states_path: Path) -> list:
    reader = shapefile.Reader(str(states_path))
    fields = [field[0] for field in reader.fields[1:]]
    if "NAME" not in fields:
        raise ValueError("State shapefile lacks the NAME field")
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
    # Keep small markers unchanged, then compress only the high-count tail so
    # densely sampled basins do not obscure their neighbours.
    values = np.asarray(n_events, dtype=float)
    return 5.0 + 0.25 * np.minimum(values, 100.0) + 0.08 * np.maximum(values - 100.0, 0.0)


def save_all(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white")


def plot_spatial(
    summary: pd.DataFrame, states: list, output_dir: Path, palette_option: str
) -> None:
    text_color = "#22262C"
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 9.15), facecolor="white")
    total_events = int(summary["n_total"].sum())
    maps = class_cmaps(palette_option)

    for ax, cluster, letter in zip(axes, CLASS_ORDER, "abc"):
        ax.set_facecolor("white")
        draw_states(ax, states)
        scatter = ax.scatter(
            summary["gauge_lon"],
            summary["gauge_lat"],
            c=summary[f"proportion_c{cluster}"],
            cmap=maps[cluster],
            vmin=0,
            vmax=1,
            s=marker_area(summary["n_total"]),
            edgecolor="#4A535E",
            linewidth=0.18,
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

        class_events = int(summary[f"n_c{cluster}"].sum())
        ax.set_title(
            f"({letter}) {CLASS_NAMES[cluster]}  |  "
            f"{class_events:,} events ({class_events / total_events:.1%})",
            loc="left",
            fontsize=9.0,
            fontweight="bold",
            color=text_color,
            pad=5,
        )
        colorbar = fig.colorbar(scatter, ax=ax, fraction=0.024, pad=0.018, aspect=22)
        colorbar.set_label("Within-basin proportion", color=text_color, fontsize=7.5, labelpad=5)
        colorbar.set_ticks([0, 0.5, 1])
        colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        colorbar.ax.tick_params(colors=text_color, labelsize=7, length=2)
        colorbar.outline.set_edgecolor("#7D848D")

    size_values = [50, 100, 150, 200]
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=np.sqrt(marker_area(value)),
            markerfacecolor="#A6ADB7",
            markeredgecolor="#4A535E",
            markeredgewidth=0.18,
            label=str(value),
        )
        for value in size_values
    ]
    legend = axes[0].legend(
        handles=handles,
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
    plt.setp(legend.get_texts(), color=text_color)
    legend.get_title().set_color(text_color)

    fig.suptitle(
        "Spatial distribution of the process-guided three-class flood-response partition",
        color=text_color,
        fontsize=10.7,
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
    fig.subplots_adjust(left=0.035, right=0.92, top=0.942, bottom=0.032, hspace=0.11)
    stem = (
        "process_reclassified_k3_spatial_distribution_precip_reference_palette"
        if palette_option == "current"
        else f"process_reclassified_k3_spatial_palette_{palette_option}"
    )
    save_all(fig, output_dir / f"{stem}_fine_edges")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    configure_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assignments = read_assignments(args.assignments)
    summary = build_basin_summary(assignments, args.coordinates)
    states = load_states(args.states)
    plot_spatial(summary, states, args.output_dir, args.palette_option)
    summary.to_csv(args.output_dir / "process_reclassified_k3_basin_spatial_source_data.csv", index=False)

    qa = {
        "core_conclusion": (
            "The process-guided classes have distinct basin-scale prevalence patterns across CONUS."
        ),
        "figure_archetype": "spatial quantitative grid",
        "backend": "Python/matplotlib",
        "n_events": int(len(assignments)),
        "n_basins": int(assignments["basin_id"].nunique()),
        "scenarios": sorted(assignments["scenario"].unique().tolist()),
        "class_event_counts": {str(k): v for k, v in EXPECTED_CLASS_COUNTS.items()},
        "display_class_names": CLASS_NAMES,
        "display_label_caveat": "Dominated labels are display shorthand; classification and physical validation status are unchanged.",
        "marker_encoding": (
            "area encodes total event count per basin across both scenarios; "
            "area is linear through 100 events, then compressed: "
            "5 + 0.25*min(n,100) + 0.08*max(n-100,0)"
        ),
        "marker_edges": "grey-black, 0.18 pt",
        "colour_encoding": "within-basin class proportion; common 0 to 1 scale",
        "precipitation_palette": (
            "user-reference yellow-green-cyan-blue palette; exact zero rendered pure white"
        ),
        "palette_option": args.palette_option,
        "soil_water_palette": (
            "user-reference white to turquoise to dark green"
            if args.palette_option.endswith("soil_reference") or args.palette_option == "all_reference"
            else "previous palette"
        ),
        "snow_palette": (
            "user-reference white to pale blue to violet to dark burgundy"
            if args.palette_option == "all_reference"
            else "alternative preview palette"
        ),
        "missing_coordinates": 0,
        "excluded_events": 0,
        "exports": ["png", "svg", "pdf", "tiff"],
        "adaptation_level": "structural adaptation of the prior three-class spatial map",
    }
    (args.output_dir / f"spatial_figure_qa_{args.palette_option}_fine_edges.json").write_text(
        json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(qa, indent=2, ensure_ascii=False))
    print(f"Outputs: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
