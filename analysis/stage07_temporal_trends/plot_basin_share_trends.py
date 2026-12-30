"""Basin-specific share or count trends alongside pooled flood-count histories."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import is_color_like, LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
import scipy
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis/stage03_flood_classification"))
from plot_class_frequency import COLORS, DEFAULT_INPUT, load_events, summarize, summarize_daily
from plot_annual_rolling_trend import DISPLAY_NAMES, annual_trends, bh_adjust
from plot_process_reclassified_spatial import draw_states, load_states

DEFAULT_STATES = HERE.parents[1] / "data/map/gz_2010_us_040_00_500k.shp"
INCREASE_COLOR = "#B1232C"
DECREASE_COLOR = "#275292"
# Blue-to-red anchors sampled from the user-provided strip; neutral center is white.
REFERENCE_SWATCHES = ["#012C61", "#185BA3", "#287FBB", "#5AA4CC", "#98C9E1",
                     "#CAE3EE", "#ECF3F8", "#F7F7F7", "#FCECE3", "#FDD7BF",
                     "#F6AC88", "#E1775B", "#C83E38", "#A70021", "#670019"]


def robust_color_limit(points: pd.DataFrame, slope_column: str, percentile: float = 95) -> float:
    """Shared symmetric display range; never filter or alter fitted trends."""
    values = points.loc[points.status == "estimated", slope_column].to_numpy(dtype=float)
    if not 0 < percentile <= 100 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Need finite estimated slopes and a percentile in (0, 100]")
    limit = float(np.percentile(np.abs(values), percentile))
    if limit <= 0:
        raise ValueError("Continuous colors require a positive trend range")
    return limit


def class_color_limits(points: pd.DataFrame, slope_column: str, percentile: float = 95) -> dict[int, float]:
    return {class_id: robust_color_limit(points.loc[points.class_id == class_id], slope_column, percentile)
            for class_id in (1, 2, 3)}


def add_trend_colorbar(fig, color_ax, cmap, limit, metric, label_above=False):
    norm = Normalize(-limit, limit, clip=True)
    colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=color_ax,
                           orientation="horizontal", extend="both", extendrect=True, ticks=[-limit, 0, limit])
    colorbar.set_ticklabels([f"{v:.2f}" for v in (-limit, 0, limit)])
    colorbar.ax.tick_params(labelsize=7, colors="black", length=2, pad=2)
    colorbar.outline.set_linewidth(0.4)
    unit = "events/decade" if metric == "count" else "percentage points/decade"
    label = "Trend in annual flood count (events decade⁻¹)" if metric == "count" else f"Trend ({unit})"
    colorbar.set_label(label, fontsize=7, color="black", labelpad=2,
                       fontfamily=["Arial", "DejaVu Sans"])
    if label_above:
        colorbar.ax.xaxis.set_label_position("top")


def legend_ring_patch(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    diameter = height * 0.95
    return Ellipse((width / 2 - xdescent, height / 2 - ydescent), diameter, diameter)


def share_annual_table(events: pd.DataFrame) -> pd.DataFrame:
    basins = sorted(events.basin_id.unique())
    index = pd.MultiIndex.from_product([basins, range(1981, 2011), (1, 2, 3)],
                                      names=["basin_id", "water_year", "class_id"])
    counts = events.groupby(["basin_id", "water_year", "new_class"]).size()
    counts.index = counts.index.set_names(index.names)
    annual = counts.reindex(index, fill_value=0).rename("class_events").reset_index()
    annual["total_events"] = annual.groupby(["basin_id", "water_year"]).class_events.transform("sum")
    annual["share_percent"] = annual.class_events / annual.total_events.replace(0, np.nan) * 100
    annual["used_for_regression"] = (annual.water_year >= 1982) & (annual.total_events > 0)
    return annual


def fit_calendar_hac(years: np.ndarray, share: np.ndarray, maxlags: int = 1) -> dict:
    """OLS plus calendar-lag Newey-West: never connect across a missing year.

    Missing-year score contributions are zero on the full annual grid; the
    finite-sample correction and t degrees of freedom use observed years only.
    """
    years, share = np.asarray(years, dtype=float), np.asarray(share, dtype=float)
    if len(years) < 3 or share.shape != years.shape or not np.isfinite(share).all():
        raise ValueError("Need at least three finite annual shares")
    if not np.isfinite(years).all() or not np.all(np.diff(years) > 0):
        raise ValueError("Years must be finite, unique and strictly increasing")
    if not np.all(years == np.floor(years)) or not 0 <= maxlags < len(years):
        raise ValueError("Invalid annual years or HAC lag")
    reference = years.mean()
    design = np.column_stack([np.ones(len(years)), years - reference])
    beta = np.linalg.lstsq(design, share, rcond=None)[0]
    residual = share - design @ beta
    inverse = np.linalg.inv(design.T @ design)
    scores = design * residual[:, None]
    meat = scores.T @ scores
    for lag in range(1, maxlags + 1):
        later, earlier = np.where(years[:, None] - years[None, :] == lag)
        cross = scores[later].T @ scores[earlier]
        meat += (1 - lag / (maxlags + 1)) * (cross + cross.T)
    covariance = inverse @ meat @ inverse * len(years) / (len(years) - 2)
    se = np.sqrt(max(covariance[1, 1], 0))
    p = 2 * stats.t.sf(abs(beta[1] / se), len(years) - 2) if se > 0 else np.nan
    radius = stats.t.ppf(0.975, len(years) - 2) * se
    return {"slope_pp_per_decade": beta[1] * 10, "p": p,
            "slope_ci95_low": (beta[1] - radius) * 10,
            "slope_ci95_high": (beta[1] + radius) * 10,
            "reference_year": reference, "intercept_share_percent": beta[0]}


def basin_trends(annual: pd.DataFrame, min_years: int = 20, min_events: int = 60,
                 class_min_events: tuple[int, int, int] | None = None,
                 metric: str = "share") -> pd.DataFrame:
    if metric not in ("share", "count"):
        raise ValueError("metric must be share or count")
    response_column = "share_percent" if metric == "share" else "class_events"
    slope_column = "slope_pp_per_decade" if metric == "share" else "slope_events_per_decade"
    intercept_column = "intercept_share_percent" if metric == "share" else "intercept_annual_count"
    rows = []
    for (basin, class_id), part in annual.groupby(["basin_id", "class_id"], sort=True):
        train = part.loc[part.used_for_regression].sort_values("water_year")
        total = int(part.loc[part.water_year >= 1982, "total_events"].sum())
        row = {"basin_id": basin, "class_id": class_id, "class_name": DISPLAY_NAMES[class_id],
               "valid_years": len(train), "total_events_1982_2010": total,
               "class_events_1982_2010": int(train.class_events.sum()),
               slope_column: np.nan, "p": np.nan,
               "slope_ci95_low": np.nan, "slope_ci95_high": np.nan,
               "reference_year": np.nan, intercept_column: np.nan}
        class_count = row["class_events_1982_2010"]
        if class_min_events is not None:
            # Three annual observations are the algebraic minimum for a
            # two-parameter regression with residual degrees of freedom.
            insufficient = len(train) < 3 or (0 < class_count < class_min_events[class_id - 1])
        else:
            insufficient = len(train) < min_years or total < min_events
        if insufficient:
            row["status"] = "insufficient_data"
        elif np.ptp(train[response_column].to_numpy()) < 1e-12:
            row.update(status="no_class_events" if train.class_events.sum() == 0 else f"constant_{metric}",
                       slope_ci95_low=0.0, slope_ci95_high=0.0,
                       reference_year=float(train.water_year.mean()))
            row[slope_column] = 0.0
            row[intercept_column] = float(train[response_column].iloc[0])
        else:
            fit = fit_calendar_hac(train.water_year.to_numpy(), train[response_column].to_numpy())
            if metric == "count":
                # The same linear/HAC calculation applies; rename the units,
                # never convert counts to shares or normalize by basin totals.
                fit[slope_column] = fit.pop("slope_pp_per_decade")
                fit[intercept_column] = fit.pop("intercept_share_percent")
            row.update(fit)
            row["status"] = "estimated"
        rows.append(row)
    result = pd.DataFrame(rows)
    result["q_bh_all_estimable_tests"] = np.nan
    finite = result.p.notna()
    result.loc[finite, "q_bh_all_estimable_tests"] = bh_adjust(result.loc[finite, "p"].to_numpy())
    return result


def binary_trend_colors(points: pd.DataFrame, slope_column: str = "slope_pp_per_decade",
                        white_neutral: bool = False,
                        trend_colors: tuple[str, str] = (INCREASE_COLOR, DECREASE_COLOR)) -> list[str]:
    colors = []
    for row in points.itertuples():
        if row.status == "insufficient_data":
            colors.append("#FFFFFF")
        elif not np.isfinite(getattr(row, slope_column)):
            raise ValueError("A sufficient-data trend must have a finite slope")
        elif abs(getattr(row, slope_column)) <= 1e-10:
            colors.append("#FFFFFF" if white_neutral else "#DDDDDD")
        else:
            colors.append(trend_colors[0] if getattr(row, slope_column) > 0 else trend_colors[1])
    return colors


def threshold_reference(results: pd.DataFrame, slope_column: str = "slope_pp_per_decade") -> pd.DataFrame:
    """Describe fixed thresholds without choosing one from the result counts."""
    tested = results.loc[(results.status == "estimated") & results.p.notna()]
    rows = []
    for metric in ("p", "q_bh_all_estimable_tests"):
        for alpha in (0.10, 0.05, 0.01):
            for class_id in (1, 2, 3, 0):
                part = tested if class_id == 0 else tested.loc[tested.class_id == class_id]
                chosen = part.loc[part[metric] < alpha]
                rows.append({"criterion": metric, "threshold": alpha,
                             "class_id": class_id, "class_name": "All class tests" if class_id == 0 else DISPLAY_NAMES[class_id],
                             "n_tests": len(part), "n_below_threshold": len(chosen),
                             "n_increasing": int((chosen[slope_column] > 0).sum()),
                             "n_decreasing": int((chosen[slope_column] < 0).sum()),
                             "n_unique_basins": chosen.basin_id.nunique()})
    return pd.DataFrame(rows)


def add_significance_rings(ax: plt.Axes, points: pd.DataFrame, threshold: float | None) -> int:
    if threshold is None:
        return 0
    selected = points.loc[(points.status == "estimated") & (points.p < threshold)]
    # Ellipses in data coordinates appear circular at the fixed CONUS aspect.
    for row in selected.itertuples():
        ax.add_patch(Ellipse((row.gauge_lon, row.gauge_lat), 1.48, 1.184,
                            facecolor="none", edgecolor="black", linewidth=0.35,
                            linestyle=(0, (4, 3)), zorder=5))
    return len(selected)


def plot_figure(mapped: pd.DataFrame, daily: pd.DataFrame, annual: pd.DataFrame,
                overall: pd.DataFrame, states: list, output: Path,
                threshold: float | None, metric: str = "share", white_neutral: bool = False,
                marker_size: float = 11,
                trend_colors: tuple[str, str] = (INCREASE_COLOR, DECREASE_COLOR),
                color_limit: float | dict[int, float] | None = None, color_percentile: float = 95,
                pdf_pages=None, pooled_basin_counts: dict[int, int] | None = None) -> int:
    slope_column = "slope_pp_per_decade" if metric == "share" else "slope_events_per_decade"
    legend_metric = "share" if metric == "share" else "count"
    cmap = LinearSegmentedColormap.from_list("user_reference_red_white_blue", REFERENCE_SWATCHES, N=257)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 7, "axes.titlesize": 9, "axes.labelsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "text.color": "black", "axes.labelcolor": "black",
                         "xtick.color": "black", "ytick.color": "black",
                         "svg.fonttype": "none", "pdf.fonttype": 42, "legend.frameon": False})
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.5), gridspec_kw={"width_ratios": [1.08, 1]})
    ring_count = 0
    for i, class_id in enumerate((1, 2, 3)):
        left, right = axes[i]
        label = DISPLAY_NAMES[class_id].split("  ", 1)[1]
        part = mapped.loc[mapped.class_id == class_id]
        limit = color_limit[class_id] if isinstance(color_limit, dict) else color_limit
        norm = None if limit is None else Normalize(-limit, limit, clip=True)
        draw_states(left, states)
        constant_mask = part.status.isin(["no_class_events", f"constant_{metric}"]) | (
            (part.status == "estimated") & (part[slope_column].abs() <= 1e-10))
        colored = part.loc[(part.status != "insufficient_data") & ~constant_mask]
        insufficient = part.loc[part.status == "insufficient_data"]
        left.scatter(insufficient.gauge_lon, insufficient.gauge_lat, s=marker_size,
                     facecolors="white", edgecolors="#888888", linewidths=0.4, zorder=3)
        # Optional style-only merge of neutral categories; source statuses remain separate.
        constant = part.loc[constant_mask]
        left.scatter(constant.gauge_lon, constant.gauge_lat, s=marker_size,
                     facecolors="white" if white_neutral else "#DDDDDD",
                     edgecolors="#888888" if white_neutral else "#555555",
                     linewidths=0.4 if white_neutral else 0.15, zorder=3)
        color_options = {"c": binary_trend_colors(colored, slope_column, trend_colors=trend_colors)} if norm is None else {
            "c": colored[slope_column].to_numpy(), "cmap": cmap, "norm": norm}
        left.scatter(colored.gauge_lon, colored.gauge_lat, **color_options,
                     s=marker_size, edgecolors="#555555", linewidths=0.15, zorder=4)
        ring_count += add_significance_rings(left, part, threshold)
        left.set_xlim(-125, -66)
        left.set_ylim(24, 50)
        left.set_aspect(1.25)
        left.set_xticks([])
        left.set_yticks([])
        for spine in left.spines.values():
            spine.set_visible(False)
        label = label.replace("Precipitation-dominated floods", "Recent precipitation-dominated floods")
        label = label.replace("Soil-moisture", "Excess soil moisture")
        left.set_title(f"({chr(97 + i * 2)})", loc="left", fontsize=9, fontweight="bold", pad=7)
        left.annotate(label, xy=(0, 1), xycoords="axes fraction", xytext=(16, 7),
                      textcoords="offset points", fontsize=7, fontweight="normal", va="baseline")
        if isinstance(color_limit, dict):
            color_ax = left.inset_axes([0.08, -0.11, 0.84, 0.045])
            add_trend_colorbar(fig, color_ax, cmap, limit, metric, label_above=True)
        series = daily.loc[daily.class_id == class_id]
        points = annual.loc[annual.class_id == class_id].sort_values("water_year")
        valid = points.loc[points.used_for_regression]
        incomplete = points.loc[~points.used_for_regression]
        right.plot(series.date, series.n_events_360d_total, color=COLORS[class_id], linewidth=1.05, alpha=0.8)
        right.scatter(valid.annual_point_date, valid.n_events, s=14, color=COLORS[class_id],
                      edgecolors="white", linewidths=0.4, zorder=4)
        right.scatter(incomplete.annual_point_date, incomplete.n_events, s=14,
                      facecolors="white", edgecolors=COLORS[class_id], linewidths=0.7, zorder=4)
        right.plot(valid.annual_point_date, valid.fitted_annual_count, color="#252B33", linewidth=1.25, linestyle="--")
        row = overall.loc[overall.class_id == class_id].iloc[0]
        # Three decimals round the recent precipitation result up to 0.050.
        p = row.p_hac_lag1
        precision = 4 if round(p, 3) == .05 else 3
        annotation = f"Slope = {row.slope_events_per_decade:+.2f} events/decade; p = {p:.{precision}f}"
        if pooled_basin_counts is not None:
            annotation += f"\nn = {pooled_basin_counts[class_id]} basins"
        right.text(0.03, 0.95, annotation,
                   transform=right.transAxes,
                   va="top", fontsize=7, color="black")
        right.set_ylim(0, max(series.n_events_360d_total.max(), points.n_events.max()) * 1.22)
        right.set_xlim(pd.Timestamp("1980-10-01"), pd.Timestamp("2011-02-01"))
        right.xaxis.set_major_locator(mdates.YearLocator(10))
        right.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        right.tick_params(labelbottom=i == 2, labelsize=7)
        right.set_ylabel("Number of flood events", fontsize=7)
        right.grid(axis="y", color="#E3E7EB", linewidth=0.5)
        right.set_axisbelow(True)
        right.spines[["top", "right"]].set_visible(False)
        right.spines[["left", "bottom"]].set_color("#69737E")
        right.set_title(f"({chr(98 + i * 2)})", loc="left", fontsize=9, fontweight="bold", pad=7)
        right.annotate(label, xy=(0, 1), xycoords="axes fraction", xytext=(16, 7),
                       textcoords="offset points", fontsize=7, fontweight="normal", va="baseline")
    axes[-1, 1].set_xlabel("Year", fontsize=7)
    fig.subplots_adjust(left=0.025, right=0.985, bottom=0.18, top=0.96, wspace=0.32, hspace=0.35)
    map_handles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor=trend_colors[0],
                          markeredgecolor="#555555", markersize=np.sqrt(marker_size), label=f"Increasing {legend_metric}"),
                   Line2D([], [], marker="o", linestyle="none", markerfacecolor=trend_colors[1],
                          markeredgecolor="#555555", markersize=np.sqrt(marker_size), label=f"Decreasing {legend_metric}"),
                   Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                          markeredgecolor="#888888", markersize=np.sqrt(marker_size),
                          label="Insufficient / no events" if white_neutral else "Insufficient data")]
    if not white_neutral:
        map_handles += [
                   Line2D([], [], marker="o", linestyle="none", markerfacecolor="#DDDDDD",
                          markeredgecolor="#555555", markersize=np.sqrt(marker_size), label=f"Constant {legend_metric}")]
    if norm is None:
        fig.legend(handles=map_handles, loc="lower center", bbox_to_anchor=(0.25, 0.055),
                   ncol=2, fontsize=7, handletextpad=0.35, columnspacing=0.8)
    else:
        if not isinstance(color_limit, dict):
            color_ax = fig.add_axes([0.07, 0.106, 0.38, 0.014])
            add_trend_colorbar(fig, color_ax, cmap, color_limit, metric)
        neutral_handles = map_handles[2:]
        if threshold is not None:
            neutral_handles.append(Ellipse((0, 0), 1, 1, facecolor="none", edgecolor="black",
                                           linewidth=0.35, linestyle=(0, (4, 3)),
                                           label=f"Dashed rings: p < {threshold:g}"))
        if isinstance(color_limit, dict):
            axes[0, 0].legend(handles=neutral_handles, loc="lower left", bbox_to_anchor=(-.044, .0065),
                              ncol=1, fontsize=7, handletextpad=.35, borderaxespad=0,
                              labelspacing=.4, borderpad=.15, frameon=True, facecolor="white",
                              edgecolor="none", framealpha=1,
                              handler_map={Ellipse: HandlerPatch(patch_func=legend_ring_patch)})
        else:
            fig.legend(handles=neutral_handles, loc="lower center", bbox_to_anchor=(0.25, 0.011),
                       ncol=1, fontsize=7, handletextpad=0.35,
                       handler_map={Ellipse: HandlerPatch(patch_func=legend_ring_patch)})
    line_handles = [Line2D([], [], color="#737D89", linewidth=1.1, label="360-day flood count"),
                    Line2D([], [], color="#737D89", marker="o", linestyle="none", markersize=3.8,
                           label="Annual count (water year)"),
                    Line2D([], [], color="#252B33", linestyle="--", linewidth=1.25, label="Linear trend")]
    if isinstance(color_limit, dict):
        axes[0, 1].legend(handles=line_handles, loc="lower right", bbox_to_anchor=(.99, .01),
                          fontsize=7, handlelength=2, labelcolor="black", borderaxespad=0,
                          labelspacing=.15, borderpad=.15, frameon=True, facecolor="white",
                          edgecolor="none", framealpha=1)
    else:
        fig.legend(handles=line_handles, loc="lower left", bbox_to_anchor=(0.58, 0.02),
                   fontsize=7, handlelength=2, labelcolor="black")
    if threshold is not None and norm is None:
        axes[0, 0].text(0.01, -0.1, f"Dashed rings: p < {threshold:g}",
                       transform=axes[0, 0].transAxes, fontsize=7)
    tag = "no_threshold" if threshold is None else f"p{threshold:g}".replace(".", "p")
    encoding = "binary_red_blue" if norm is None else f"continuous_red_blue_q{color_percentile:g}"
    if isinstance(color_limit, dict):
        encoding += "_class_scales"
    stem = output / f"basin_{metric}_trends_and_total_frequency_{encoding}_{tag}"
    save_options = ({"bbox_inches": matplotlib.transforms.Bbox.from_bounds(
        0, 7.5 - 472.08 / 72, 7.2, 472.08 / 72)} if isinstance(color_limit, dict) else {})
    fig.savefig(stem.with_suffix(".png"), dpi=600, **save_options)
    if pdf_pages is None:
        fig.savefig(stem.with_suffix(".pdf"), **save_options)
    else:
        pdf_pages.savefig(fig, **save_options)
    fig.savefig(stem.with_suffix(".svg"), **save_options)
    plt.close(fig)
    return ring_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--coordinates", type=Path, default=ROOT / "CAMELS531_retrain/basin_coordinates.csv")
    parser.add_argument("--states", type=Path, default=DEFAULT_STATES)
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs/binary_red_blue")
    parser.add_argument("--trend-metric", choices=("share", "count"), default="share",
                        help="Left maps: annual class percentage or unnormalized annual class count")
    parser.add_argument("--white-neutral-markers", action="store_true",
                        help="Render formerly grey no-event/constant markers white; statistics unchanged")
    parser.add_argument("--map-marker-size", type=float, default=11,
                        help="Map marker area in points squared; equal for all basins")
    parser.add_argument("--trend-colors", nargs=2, default=(INCREASE_COLOR, DECREASE_COLOR),
                        metavar=("INCREASE", "DECREASE"), help="Two map colors encoding direction only")
    parser.add_argument("--color-mode", choices=("binary", "continuous"), default="binary")
    parser.add_argument("--color-scale", choices=("shared", "class"), default="shared",
                        help="Continuous range pooled across classes or independently computed per class")
    parser.add_argument("--color-percentile", type=float, default=95,
                        help="Percentile of absolute estimated slopes for shared symmetric color clipping")
    parser.add_argument("--min-years", type=int, default=20)
    parser.add_argument("--min-events", type=int, default=60)
    parser.add_argument("--class-min-events", type=int, nargs=3, metavar=("SNOW", "RAIN", "SOIL"),
                        help="Use only these category event-count thresholds; ignore common min-years/min-events")
    parser.add_argument("--p-threshold", type=float, default=None)
    args = parser.parse_args()
    if not np.isfinite(args.color_percentile) or not 0 < args.color_percentile <= 100:
        parser.error("color-percentile must be in (0, 100]")
    if not np.isfinite(args.map_marker_size) or args.map_marker_size <= 0:
        parser.error("map-marker-size must be finite and positive")
    if not all(is_color_like(color) for color in args.trend_colors):
        parser.error("trend-colors must be two valid matplotlib colors")
    if not 3 <= args.min_years <= 29 or args.min_events < 1:
        parser.error("min-years must be 3..29 and min-events must be positive")
    if args.p_threshold is not None and not 0 < args.p_threshold < 1:
        parser.error("p-threshold must be between 0 and 1")
    if args.class_min_events is not None and any(v < 1 for v in args.class_min_events):
        parser.error("class-min-events must be three positive integers")
    events, n_basins = load_events(args.assignments)
    annual = share_annual_table(events)
    results = basin_trends(annual, args.min_years, args.min_events,
                           None if args.class_min_events is None else tuple(args.class_min_events),
                           metric=args.trend_metric)
    slope_column = "slope_pp_per_decade" if args.trend_metric == "share" else "slope_events_per_decade"
    coordinates = pd.read_csv(args.coordinates, dtype={"basin_id": str})
    coordinates["basin_id"] = coordinates.basin_id.str.zfill(8)
    mapped = results.merge(coordinates[["basin_id", "gauge_lon", "gauge_lat"]], on="basin_id",
                           how="left", validate="many_to_one")
    if not np.isfinite(mapped[["gauge_lon", "gauge_lat"]].to_numpy()).all():
        raise ValueError("Missing or non-finite basin coordinates")
    if not mapped.gauge_lon.between(-125, -66).all() or not mapped.gauge_lat.between(24, 50).all():
        raise ValueError("Coordinates outside the CONUS map extent")
    color_limit = None
    if args.color_mode == "continuous":
        color_limit = (class_color_limits(mapped, slope_column, args.color_percentile) if args.color_scale == "class"
                       else robust_color_limit(mapped, slope_column, args.color_percentile))
    pooled_annual, _ = summarize(events, n_basins)
    overall, pooled_source = annual_trends(pooled_annual)
    daily = summarize_daily(events, n_basins)
    if annual.class_events.sum() != len(events):
        raise ValueError("Event totals not conserved")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    annual.to_csv(args.output_dir / f"basin_annual_class_{'shares' if args.trend_metric == 'share' else 'counts'}.csv", index=False)
    mapped.to_csv(args.output_dir / f"basin_{args.trend_metric}_trend_results.csv", index=False)
    if color_limit is not None:
        display = mapped[["basin_id", "class_id", "status", slope_column]].copy()
        display["color_limit"] = display.class_id.map(color_limit) if isinstance(color_limit, dict) else color_limit
        display["display_slope"] = display[slope_column].clip(-display.color_limit, display.color_limit)
        display["color_clipped"] = (display.status == "estimated") & (display[slope_column].abs() > display.color_limit)
        display.to_csv(args.output_dir / "map_color_display_values.csv", index=False)
    threshold_reference(mapped, slope_column).to_csv(args.output_dir / "p_threshold_reference.csv", index=False)
    pooled_source.to_csv(args.output_dir / "pooled_annual_source.csv", index=False)
    overall.to_csv(args.output_dir / "pooled_regression_summary.csv", index=False)
    daily[["date", "class_id", "n_events", "n_events_360d_total"]].to_csv(
        args.output_dir / "pooled_rolling_360d_source.csv", index=False)
    rings = plot_figure(mapped, daily, pooled_source, overall, load_states(args.states),
                        args.output_dir, args.p_threshold, metric=args.trend_metric,
                        white_neutral=args.white_neutral_markers,
                        marker_size=args.map_marker_size, trend_colors=tuple(args.trend_colors),
                        color_limit=color_limit, color_percentile=args.color_percentile)
    counts = mapped.groupby(["class_id", "status"]).size().unstack(fill_value=0)
    counts.to_csv(args.output_dir / "basin_data_status_summary.csv")
    metadata = {"n_events": len(events), "n_basins": n_basins,
                "source_sha256": hashlib.sha256(args.assignments.read_bytes()).hexdigest(),
                "fit_years": [1982, 2010],
                "trend_metric": args.trend_metric,
                "slope_unit": "percentage points per decade" if args.trend_metric == "share" else "events per decade (change in annual count)",
                "response_column": "share_percent" if args.trend_metric == "share" else "class_events",
                "annual_coverage_policy": "Same years as share edition: total_events > 0; absent class in such years is zero. All-class-empty years excluded because daily coverage is unknown, not asserted to be zero-flood years.",
                "min_valid_years": args.min_years if args.class_min_events is None else None,
                "min_total_events": args.min_events if args.class_min_events is None else None,
                "class_min_events": args.class_min_events,
                "technical_min_years": 3,
                "eligibility": "common rules" if args.class_min_events is None else
                    "category counts only; zero-class catalog entries retained separately in grey; at least 3 annual observations needed for regression",
                "p_threshold": args.p_threshold,
                "significance_rings": rings,
                "ring_style": {"width_degrees": 1.48, "height_degrees": 1.184,
                               "linewidth_pt": 0.35, "dash_pattern": [4, 3]},
                "map_layer_order": "neutral points zorder 3; colored points zorder 4; significance rings zorder 5",
                "white_neutral_markers": args.white_neutral_markers,
                "map_marker_area_pt2": args.map_marker_size,
                "annual_share": "100 * class events / all classified basin events; total=0 means missing, not zero share",
                "p_method": f"OLS on annual {args.trend_metric}; calendar-lag Bartlett/Newey-West HAC lag1, observed-n/(n-2) correction; two-sided t(df=n-2)",
                "q_family": "BH over all finite basin-by-class p values; raw p used for optional rings; constant/no-class responses have undefined p",
                "palette": {"encoding": args.color_mode,
                            "increasing": args.trend_colors[0] if color_limit is None else REFERENCE_SWATCHES[-1],
                            "decreasing": args.trend_colors[1] if color_limit is None else REFERENCE_SWATCHES[0],
                            "continuous_swatches": REFERENCE_SWATCHES if color_limit is not None else None,
                            "absolute_slope_percentile": args.color_percentile if color_limit is not None else None,
                            "scale_scope": args.color_scale if color_limit is not None else None,
                            "shared_symmetric_limit": color_limit if not isinstance(color_limit, dict) else None,
                            "class_symmetric_limits": color_limit if isinstance(color_limit, dict) else None,
                            "n_color_clipped": None if color_limit is None else int(display.color_clipped.sum()),
                            "colorbar_extension_shape": "rectangle" if color_limit is not None else None,
                            "extreme_policy": "clip display colors only; all raw slopes, p values and basins retained",
                            "insufficient": "#FFFFFF", "constant": "#FFFFFF" if args.white_neutral_markers else "#DDDDDD"},
                "threshold_reference": "p and BH q cutoffs 0.10, 0.05, 0.01 reported separately; thresholds are descriptive comparisons, not chosen to maximize discoveries",
                "layout": "maps left, pooled event-count series right; all text black; body/title 7 pt, panel letters 9 pt bold; right panels display signed pooled annual-count slope in events/decade and HAC p, no R2 or n annotation",
                "typography": {"font_family": "Arial with Helvetica/DejaVu Sans fallback", "body_pt": 7, "title_pt": 7, "title_weight": "normal", "panel_pt": 9, "panel_weight": "bold"},
                "software": {"python": sys.version.split()[0], "numpy": np.__version__,
                             "pandas": pd.__version__, "scipy": scipy.__version__,
                             "matplotlib": matplotlib.__version__},
                "caveats": "Exploratory catalog analysis, not climate attribution. Period-specific Q95 and different attribution models; missing daily coverage cannot be distinguished from zero detected events. Counts are not divided by annual basin totals; three counts sum to total events and can trend in the same direction. Share-mode responses are compositional. Dominated labels are user-requested shorthand, not causal verification."}
    (args.output_dir / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(counts.to_string())
    print(f"Events: {len(events):,}; basins: {n_basins}; rings: {rings}; maps: {args.color_mode} red/blue")
    if color_limit is not None:
        print(f"Color limit(s): {color_limit}; clipped colors: {display.color_clipped.sum()} (no basins removed)")
    print(f"Outputs: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
