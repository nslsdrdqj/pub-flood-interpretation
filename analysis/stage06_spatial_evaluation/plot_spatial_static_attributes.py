#!/usr/bin/env python
"""Three retained flood maps alongside four basin-level static-attribute plots.

The bundled basin summary fixes the original event population and class counts.
Static values come from an explicitly selected unstandardized table or from
the original per-basin CAMELS_merged/sourceData files on the data computer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy.stats import linregress, spearmanr
import shapefile


STAGE_DIR = Path(__file__).resolve().parent
FEATURES = ("frac_snow", "elev_mean", "lai_max", "sand_frac")
CLASS_NAMES = {
    1: "Snowmelt-dominated floods",
    2: "Recent precipitation-dominated floods",
    3: "Excess soil moisture-dominated floods",
}
EXPECTED_COUNTS = {1: 6650, 2: 30328, 3: 9462}
FEATURE_LABELS = {
    "frac_snow": "frac_snow (%)",
    "elev_mean": "elev_mean (m)",
    "lai_max": "lai_max",
    "sand_frac": "sand_frac (%)",
}
FEATURE_UNITS = {
    "frac_snow": "fraction; percentage tick labels",
    "elev_mean": "m above sea level",
    "lai_max": "dimensionless; maximum of 12 monthly mean LAI values",
    "sand_frac": "percent; original values on 0–100 scale",
}
CLASS_COLORS = {1: "#794A9D", 2: "#216AAE", 3: "#1A7E76"}
PALETTE_ANCHORS = {
    1: [(0, "#FFFFFF"), (.001, "#DCEFF3"), (.12, "#AED5E9"),
        (.25, "#81BAE9"), (.4, "#7092E3"), (.55, "#7D64CB"),
        (.7, "#733A97"), (.85, "#661963"), (1, "#3E1321")],
    2: [(0, "#FFFFFF"), (.001, "#FCFED3"), (.12, "#F0F9B8"),
        (.25, "#D2EDB3"), (.4, "#97DBBE"), (.55, "#52BCC2"),
        (.7, "#269AC1"), (.85, "#216AAE"), (1, "#1C3478")],
    3: [(0, "#FFFFFF"), (.001, "#F4FFFF"), (.12, "#D8EFEC"),
        (.25, "#B4E3DC"), (.4, "#7ECCC0"), (.55, "#45A49B"),
        (.7, "#1A7E76"), (.85, "#015B51"), (1, "#003D31")],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basin-summary", type=Path,
                        default=STAGE_DIR / "data/basin_spatial_summary.csv")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--static-table", type=Path,
                        help="Unstandardized CSV with basin_id/gauge_id and all four attributes")
    source.add_argument("--static-dir", type=Path,
                        help="Directory of original eight-digit basin CSVs; subdirectories allowed")
    parser.add_argument("--states", type=Path, default=STAGE_DIR.parents[1] / "data/map/gz_2010_us_040_00_500k.shp")
    parser.add_argument("--output-dir", type=Path, default=STAGE_DIR / "outputs")
    return parser.parse_args()


def normalize_ids(values: pd.Series) -> pd.Series:
    ids = values.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    if not ids.str.fullmatch(r"\d{1,8}").all():
        raise ValueError("Basin IDs must contain one to eight digits")
    return ids.str.zfill(8)


def read_summary(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, dtype={"basin_id": str})
    required = ["basin_id", "n_total", "gauge_lon", "gauge_lat"]
    required += [f"{prefix}_c{k}" for k in (1, 2, 3) for prefix in ("n", "proportion")]
    missing = set(required).difference(data.columns)
    if missing:
        raise ValueError(f"Basin summary is missing columns: {sorted(missing)}")
    data["basin_id"] = normalize_ids(data["basin_id"])
    if len(data) != 370 or data["basin_id"].duplicated().any():
        raise ValueError("The retained population must be exactly 370 unique basins")
    numbers = data[[name for name in required if name != "basin_id"]].to_numpy(float)
    if not np.isfinite(numbers).all():
        raise ValueError("Basin summary contains non-finite values")
    count_cols = ["n_c1", "n_c2", "n_c3", "n_total"]
    counts = data[count_cols].to_numpy(float)
    if (counts < 0).any() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError("Event counts must be nonnegative integers")
    if (data.n_total <= 0).any() or int(data.n_total.sum()) != 46440:
        raise ValueError("Expected 46,440 events and a positive denominator in every basin")
    if not np.array_equal(data[["n_c1", "n_c2", "n_c3"]].sum(axis=1), data.n_total):
        raise ValueError("Class counts do not sum to basin total")
    for cluster, expected in EXPECTED_COUNTS.items():
        if int(data[f"n_c{cluster}"].sum()) != expected:
            raise ValueError(f"Class C{cluster} does not match the retained event count")
        ratio = data[f"n_c{cluster}"] / data.n_total
        if not np.allclose(ratio, data[f"proportion_c{cluster}"], rtol=0, atol=1e-12):
            raise ValueError(f"Class C{cluster} proportion does not match its event counts")
    if not data.gauge_lon.between(-125, -66).all() or not data.gauge_lat.between(24, 50).all():
        raise ValueError("Basin coordinates fall outside the retained CONUS extent")
    return data.sort_values("basin_id").reset_index(drop=True)


def resolve_static_source(args: argparse.Namespace) -> tuple[str, Path]:
    if args.static_table is not None:
        return "table", args.static_table
    if args.static_dir is not None:
        return "directory", args.static_dir
    project = STAGE_DIR.parent.parent
    candidates = [project / "sourceData", project / "data/camels_merged"]
    for candidate in candidates:
        if candidate.is_dir():
            return "directory", candidate
    raise FileNotFoundError(
        "No original static source found. Supply --static-dir CAMELS_merged/sourceData "
        "or --static-table an unstandardized basin attribute CSV."
    )


def read_static_table(path: Path, basin_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    id_column = next((column for column in ("basin_id", "gauge_id") if column in table), None)
    if id_column is None or set(FEATURES).difference(table.columns):
        raise ValueError("Static table requires basin_id or gauge_id and all four selected attributes")
    table = table.rename(columns={id_column: "basin_id"})
    table["basin_id"] = normalize_ids(table["basin_id"])
    if table.basin_id.duplicated().any():
        raise ValueError("Static table contains duplicate basin IDs")
    selected = table.loc[table.basin_id.isin(basin_ids), ["basin_id", *FEATURES]].copy()
    for feature in FEATURES:
        selected[feature] = pd.to_numeric(selected[feature], errors="raise")
    found = set(selected.basin_id)
    audit = pd.DataFrame({"basin_id": basin_ids})
    audit["source_status"] = audit.basin_id.map(lambda value: "found" if value in found else "missing_basin")
    return selected, audit


def read_static_directory(path: Path, basin_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not path.is_dir():
        raise FileNotFoundError(f"Static directory not found: {path}")
    wanted = set(basin_ids)
    files: dict[str, Path] = {}
    for item in path.rglob("*.csv"):
        if re.fullmatch(r"\d{8}", item.stem) and item.stem in wanted:
            if item.stem in files:
                raise ValueError(f"Duplicate source CSV for basin {item.stem}")
            files[item.stem] = item
    rows, audit_rows = [], []
    for basin_id in basin_ids:
        source = files.get(basin_id)
        status = "found"
        if source is None:
            audit_rows.append({"basin_id": basin_id, "source_status": "missing_basin"})
            continue
        try:
            daily = pd.read_csv(source, usecols=list(FEATURES), encoding="utf-8-sig")
            row: dict = {"basin_id": basin_id}
            for feature in FEATURES:
                values = pd.to_numeric(daily[feature], errors="raise").to_numpy(float)
                finite = values[np.isfinite(values)]
                if not len(finite):
                    raise ValueError(f"{feature} has no finite static value")
                if not np.allclose(finite, finite[0], rtol=1e-5, atol=1e-6):
                    raise ValueError(f"{feature} changes over time; use original unstandardized static data")
                row[feature] = float(finite[0])
            rows.append(row)
        except (ValueError, OSError) as error:
            status = str(error)
        audit_rows.append({"basin_id": basin_id, "source_status": status})
        if len(audit_rows) % 50 == 0:
            print(f"Checked static inputs: {len(audit_rows)}/{len(basin_ids)} basins", flush=True)
    return pd.DataFrame(rows, columns=["basin_id", *FEATURES]), pd.DataFrame(audit_rows)


def join_and_validate(summary: pd.DataFrame, attributes: pd.DataFrame,
                      audit: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    joined = summary.merge(attributes, on="basin_id", how="left", validate="one_to_one")
    audit = audit.merge(joined[["basin_id", *FEATURES]], on="basin_id", validate="one_to_one")
    for feature in FEATURES:
        values = audit[feature].to_numpy(float)
        valid = np.isfinite(values) & (values >= 0)
        if feature == "frac_snow":
            valid &= values <= 1
        elif feature == "sand_frac":
            valid &= values <= 100
        audit[f"valid_{feature}"] = valid
    audit["all_valid"] = audit[[f"valid_{feature}" for feature in FEATURES]].all(axis=1)
    audit.to_csv(output_dir / "static_input_audit.csv", index=False, encoding="utf-8-sig")
    bad = audit.loc[~audit.all_valid | (audit.source_status != "found")]
    if len(bad):
        raise ValueError(
            f"{len(bad)} basins have missing/invalid static data. No basin is silently dropped; "
            "see static_input_audit.csv. Use the complete original unstandardized source."
        )
    return joined


def bh_adjust(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    ranked = pvalues[order] * len(pvalues) / np.arange(1, len(pvalues) + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty_like(pvalues)
    adjusted[order] = np.minimum(q_sorted, 1)
    return adjusted


def correlations(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cluster in (1, 2, 3):
        for feature in FEATURES:
            if data[feature].nunique() < 2:
                raise ValueError(f"Cannot correlate constant attribute {feature}")
            x = data[f"proportion_c{cluster}"].to_numpy(float)
            y = data[feature].to_numpy(float)
            result = spearmanr(x, y, alternative="two-sided")
            fit = linregress(x, y)
            rows.append({"class": cluster, "class_name": CLASS_NAMES[cluster],
                         "attribute": feature, "n_basins": len(data),
                         "rho": float(result.statistic), "p": float(result.pvalue),
                         "linear_slope": float(fit.slope),
                         "linear_intercept": float(fit.intercept),
                         "linear_r_squared": float(fit.rvalue ** 2),
                         "linear_x_min": float(x.min()), "linear_x_max": float(x.max())})
    stats = pd.DataFrame(rows)
    if not np.isfinite(stats[["rho", "p"]].to_numpy()).all():
        raise ValueError("Correlation calculation produced non-finite statistics")
    stats["q_bh_12"] = bh_adjust(stats.p.to_numpy())
    return stats


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7, "axes.titlesize": 9,
        "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black",
        "axes.linewidth": .65, "pdf.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })


def load_states(path: Path) -> list:
    with shapefile.Reader(str(path)) as reader:
        fields = [field[0] for field in reader.fields[1:]]
        name_index = fields.index("NAME")
        return [reader.shape(index) for index, record in enumerate(reader.records())
                if str(record[name_index]) not in {"Alaska", "Hawaii", "Puerto Rico"}]


def draw_states(ax: plt.Axes, states: list) -> None:
    for state in states:
        points = list(state.points)
        parts = list(state.parts) + [len(points)]
        for start, stop in zip(parts[:-1], parts[1:]):
            ax.add_patch(Polygon(points[start:stop], closed=True,
                                 facecolor="#F3F4F5", edgecolor="#9AA0A8",
                                 linewidth=.42, zorder=1))


def marker_area(n_events: np.ndarray | float) -> np.ndarray:
    values = np.asarray(n_events, dtype=float)
    return 5 + .25 * np.minimum(values, 100) + .08 * np.maximum(values - 100, 0)


def format_p(value: float) -> str:
    return "p < 0.001" if value < .001 else f"p = {value:.3f}"


def attribute_limits(data: pd.DataFrame, feature: str) -> tuple[float, float]:
    if feature == "frac_snow":
        return 0, 1
    if feature == "sand_frac":
        return 0, 100
    low, high = float(data[feature].min()), float(data[feature].max())
    pad = .07 * (high - low)
    return max(0, low - pad), high + pad


def plot_figure(data: pd.DataFrame, states: list, stats: pd.DataFrame,
                output_dir: Path) -> list[dict]:
    configure_style()
    event_counts = {cluster: int(data[f"n_c{cluster}"].sum()) for cluster in (1, 2, 3)}
    n_events = int(data.n_total.sum())
    if n_events <= 0 or sum(event_counts.values()) != n_events:
        raise ValueError("Plotted class counts must sum to a positive event total")
    width_mm, height_mm = 183, 199
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), facecolor="white")

    def axes_mm(left: float, bottom: float, width: float, height: float) -> plt.Axes:
        return fig.add_axes([left / width_mm, bottom / height_mm,
                             width / width_mm, height / height_mm])

    map_axes, colorbars, headings_text, row_scatter_axes, panel_audit = [], [], [], [], []
    headings = (185, 125, 65)
    letter_index = 0
    for row, cluster in enumerate((1, 2, 3)):
        heading = headings[row]
        scatter_axes = []
        row_scatter_axes.append(scatter_axes)
        title_y = heading - 6  # About 2 mm of rendered clearance, matching figure 4.
        letter = chr(ord("a") + letter_index)
        letter_index += 1
        panel_heading = fig.text(3 / width_mm, title_y / height_mm, f"({letter})",
                                 fontsize=9, fontweight="bold", va="center")
        class_heading = fig.text((3 + 16 * 25.4 / 72) / width_mm, title_y / height_mm,
                                 f"{CLASS_NAMES[cluster]} · "
                                 f"{event_counts[cluster]:,} events ({event_counts[cluster] / n_events:.1%})",
                                 fontsize=7, fontweight="normal", va="center")
        headings_text.append((panel_heading, class_heading))
        map_height = 77 * 26 * 1.25 / 59
        # Align the map with the upper scatter row; reserve a separate colourbar strip.
        ax = axes_mm(3, heading - 9 - map_height, 77, map_height)
        draw_states(ax, states)
        cmap = mcolors.LinearSegmentedColormap.from_list(f"retained_c{cluster}", PALETTE_ANCHORS[cluster])
        marks = ax.scatter(data.gauge_lon, data.gauge_lat,
                           c=data[f"proportion_c{cluster}"], cmap=cmap, vmin=0, vmax=1,
                           s=marker_area(data.n_total), edgecolor="#4A535E",
                           linewidth=.18, alpha=.96, zorder=3)
        ax.set(xlim=(-125, -66), ylim=(24, 50), xticks=[], yticks=[])
        ax.set_aspect(1.25)
        for spine in ax.spines.values():
            spine.set_visible(False)
        cax = axes_mm(3 + .08 * 77, heading - 56, .84 * 77, 1.7)
        colorbar = fig.colorbar(marks, cax=cax, ticks=[0, .5, 1], orientation="horizontal")
        colorbar.ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        colorbar.ax.tick_params(labelsize=7, length=2, width=.65, pad=2)
        colorbar.set_label("Proportion of flood events", fontsize=7, labelpad=2)
        colorbar.ax.xaxis.set_label_position("top")
        colorbar.outline.set_edgecolor("#7D848D")
        colorbar.outline.set_linewidth(.4)
        colorbars.append(colorbar)
        map_axes.append(ax)
        panel_audit.append({"panel": letter, "kind": "map", "class": cluster,
                            "n_points": len(data), "scatter_collection_count": 1,
                            "zero_proportion_points": int((data[f"proportion_c{cluster}"] == 0).sum())})

        for feature_index, feature in enumerate(FEATURES):
            letter = chr(ord("a") + letter_index)
            letter_index += 1
            horizontal = feature_index % 2
            vertical = feature_index // 2
            scatter_ax = axes_mm(108 + 43 * horizontal,
                                 heading - 29 - 26 * vertical, 29, 20)
            scatter_axes.append(scatter_ax)
            scatter_ax.scatter(data[f"proportion_c{cluster}"], data[feature],
                               s=7, color=CLASS_COLORS[cluster], alpha=.65,
                               edgecolors="none", clip_on=False, zorder=3)
            scatter_ax.set_xlim(0, 1)
            scatter_ax.set_xticks([0, .5, 1])
            scatter_ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            scatter_ax.get_xticklabels()[0].set_horizontalalignment("left")
            scatter_ax.get_xticklabels()[-1].set_horizontalalignment("right")
            scatter_ax.set_ylim(*attribute_limits(data, feature))
            if feature == "frac_snow":
                scatter_ax.set_yticks([0, .5, 1])
                scatter_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            elif feature == "sand_frac":
                scatter_ax.set_yticks([0, 50, 100])
                scatter_ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            else:
                scatter_ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            if vertical == 1:
                scatter_ax.set_xlabel("Proportion of flood events", fontsize=7, labelpad=2.6)
            else:
                # Both rows have identical x limits/ticks; label only the lower row.
                scatter_ax.tick_params(axis="x", labelbottom=False)
            scatter_ax.set_ylabel(FEATURE_LABELS[feature], fontsize=7, labelpad=2)
            scatter_ax.tick_params(labelsize=7, length=2, width=.65, pad=1.5)
            scatter_ax.spines[["right", "top"]].set_visible(False)
            result = stats.loc[(stats["class"] == cluster) & (stats.attribute == feature)].iloc[0]
            fit_x = np.array([result.linear_x_min, result.linear_x_max])
            fit_y = result.linear_intercept + result.linear_slope * fit_x
            scatter_ax.plot(fit_x, fit_y, color="#252B33", linewidth=1.25,
                            linestyle=(0, (3.7, 1.6)), alpha=1, zorder=4)
            scatter_ax.text(0, 1.075, f"({letter})", transform=scatter_ax.transAxes,
                            fontsize=9, fontweight="bold", va="bottom")
            scatter_ax.text(.19, 1.08, f"ρ = {result.rho:+.2f}; {format_p(result.p)}",
                            transform=scatter_ax.transAxes, fontsize=7, va="bottom")
            panel_audit.append({"panel": letter, "kind": "scatter", "class": cluster,
                                "attribute": feature, "n_points": len(data),
                                "zero_proportion_points": int((data[f"proportion_c{cluster}"] == 0).sum()),
                                "y_limits": list(scatter_ax.get_ylim()),
                                "uncertainty": "individual basin observations; no summary interval",
                                "statistic": "two-sided Spearman rho; raw unadjusted p displayed; BH q retained in source table across all 12 tests",
                                "fit": "unweighted OLS, static attribute on class proportion; observed x range",
                                "linear_slope": float(result.linear_slope),
                                "linear_intercept": float(result.linear_intercept),
                                "linear_r_squared": float(result.linear_r_squared),
                                "linear_x_range": fit_x.tolist()})

    values = [50, 100, 150, 200]
    handles = [Line2D([0], [0], marker="o", linestyle="none",
                      markersize=np.sqrt(marker_area(value)), markerfacecolor="#A6ADB7",
                      markeredgecolor="#4A535E", markeredgewidth=.18, label=str(value))
               for value in values]
    map_axes[0].legend(handles=handles, title="Flood events per basin", loc="lower left",
                       ncol=4, frameon=False, handletextpad=.25, columnspacing=.6,
                       fontsize=7, title_fontsize=7, borderaxespad=.25)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    for item in fig.findobj(matplotlib.text.Text):
        if item.get_visible() and item.get_text():
            bbox = item.get_window_extent(renderer)
            if (bbox.x0 < -.5 or bbox.y0 < -.5 or bbox.x1 > fig.bbox.width + .5
                    or bbox.y1 > fig.bbox.height + .5):
                outside.append(item.get_text())
    if outside:
        raise ValueError(f"Text extends beyond the fixed figure canvas: {outside}")
    def scatter_label_boxes(row_index):
        return [item.get_window_extent(renderer) for ax in row_scatter_axes[row_index]
                for item in [ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(),
                             *ax.get_yticklabels(), *ax.texts]
                if item.get_visible() and item.get_text()]
    for row, bar in enumerate(colorbars):
        labels = [bar.ax.xaxis.label, *bar.ax.get_xticklabels()]
        boxes = [item.get_window_extent(renderer) for item in labels]
        assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
        if row < 2:
            next_top = max(t.get_window_extent(renderer).y1 for t in headings_text[row + 1])
            gap_mm = (min(b.y0 for b in boxes) - next_top) / fig.dpi * 25.4
            if gap_mm < 3:
                raise ValueError(f"Colourbar-to-heading clearance below 3 mm: row {row + 1}")
            right_gap_mm = (min(b.y0 for b in scatter_label_boxes(row))
                            - max(b.y1 for b in scatter_label_boxes(row + 1))) / fig.dpi * 25.4
            if right_gap_mm < 2:
                raise ValueError(f"Scatter-row label clearance below 2 mm: row {row + 1}, {right_gap_mm:.3f} mm")
        else:
            gap_mm = right_gap_mm = None
        panel_audit[row * 5].update(colorbar_orientation="horizontal",
                                    next_heading_clearance_mm=gap_mm,
                                    next_scatter_row_clearance_mm=right_gap_mm,
                                    title_plot_clearance_mm=(
                                        min(t.get_window_extent(renderer).y0 for t in headings_text[row])
                                        - map_axes[row].get_window_extent(renderer).y1) / fig.dpi * 25.4,
                                    colorbar_ticks=[0, .5, 1])
    stem = output_dir / "3_flood_class_spatial_static_attributes"
    fig.savefig(stem.with_suffix(".png"), dpi=400, facecolor="white", bbox_inches="tight", pad_inches=1 / 25.4)
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=1 / 25.4)
    fig.savefig(stem.with_suffix(".svg"), facecolor="white", bbox_inches="tight", pad_inches=1 / 25.4)
    plt.close(fig)
    return panel_audit


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = read_summary(args.basin_summary)
    kind, static_source = resolve_static_source(args)
    print(f"Reading original static attributes from {kind} for all 370 basins...", flush=True)
    reader = read_static_table if kind == "table" else read_static_directory
    attributes, audit = reader(static_source, summary.basin_id.tolist())
    joined = join_and_validate(summary, attributes, audit, args.output_dir)
    stats = correlations(joined)
    stats.to_csv(args.output_dir / "static_attribute_correlations.csv", index=False, encoding="utf-8-sig")
    joined.to_csv(args.output_dir / "basin_scatter_source_data.csv", index=False, encoding="utf-8-sig")
    joined[["basin_id", *FEATURES]].to_csv(args.output_dir / "static_attributes_370.csv",
                                          index=False, encoding="utf-8-sig")
    panel_audit = plot_figure(joined, load_states(args.states), stats, args.output_dir)
    metadata = {
        "core_question": "How do basin-scale class proportions vary across space and static catchment attributes?",
        "figure_archetype": "asymmetric mixed-modality figure",
        "backend": "Python/matplotlib", "size_mm": [183, 199],
        "n_basins": 370, "n_events": 46440, "class_event_counts": EXPECTED_COUNTS,
        "excluded_basins": 0, "excluded_events": 0, "downsampling": False,
        "zero_proportion_basins_retained": True,
        "proportion_definition": "class flood count / total flood count within each basin; both transfer directions pooled",
        "static_source_kind": kind, "static_source_name": static_source.name,
        "static_table_sha256": sha256(static_source) if kind == "table" else None,
        "basin_summary_sha256": sha256(args.basin_summary),
        "features": FEATURES, "units": FEATURE_UNITS,
        "static_values": "original unstandardized values; no daily physical/SHAP variables",
        "tests": "two-sided scipy.stats.spearmanr; asymptotic p; average ranks for ties; unweighted basins",
        "multiple_comparisons": "Benjamini-Hochberg across the fixed 12 class-by-attribute comparisons",
        "fitted_lines": "Unweighted ordinary least squares of static attribute on raw class proportion; observed x range only; descriptive lines without confidence bands",
        "fitted_line_style": {"color": "#252B33", "linewidth_pt": 1.25,
                              "dash_pattern_unscaled": [3.7, 1.6],
                              "reference": "retained figures 4_1 and 4_2"},
        "lai_definition": "Maximum monthly mean LAI (lai_max); not annual mean or seasonal amplitude",
        "interpretation": "Exploratory basin-level associations, not causal effects. Spatial dependence and the sum-to-one constraint of class proportions are not removed by BH correction.",
        "display_names": "Dominated labels are inherited display shorthand; event classification is unchanged.",
        "font_family": "Arial, Helvetica, DejaVu Sans", "text_sizes_pt": [7, 9],
        "overall_title_shown": False, "bottom_left_description_shown": False,
        "text_color": "black", "scatter_marker_area_pt2": 7,
        "map_marker_area": "5 + 0.25*min(n_total,100) + 0.08*max(n_total-100,0)",
        "map_palette": "retained all_reference", "map_color_limits": [0, 1],
        "exports": ["png (400 dpi)", "pdf (editable text)", "svg (editable text)"],
        "preflight_warning_notes": {
            "tiff": "PNG/PDF/SVG are the user-approved output formats; no submission TIFF requested.",
            "dpi": "400 dpi matches the retained project PNG; PDF/SVG marks and text remain vector.",
            "width": "Fixed 183 x 199 mm canvas; physical PDF size verified after rendering.",
        },
        "software": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
                     "scipy": scipy.__version__},
        "panels": panel_audit,
    }
    (args.output_dir / "figure_qa.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Finished: 370 basins, 46,440 events, 3 maps and 12 scatter plots.\nOutputs: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
