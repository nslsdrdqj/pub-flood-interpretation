#!/usr/bin/env python
"""Figure 3. Match daily physical histories to the final 60 input lags.

Only C1 and C3 physical histories are re-extracted from daily Caravan files.
C2 uses the saved 60-day precipitation data and its earlier IQR rendering.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.transforms import offset_copy
import numpy as np
import pandas as pd

if __package__:
    from .plot_physical_context import SWE, caravan_files, physical_series, read_daily
else:
    from plot_physical_context import SWE, caravan_files, physical_series, read_daily


LONG_DAYS = 720
SHORT_DAYS = 60
BODY_FONT_SIZE = 7
HEADER_FONT_SIZE = 7
STAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = STAGE_DIR.parent.parent
CLASS_NAMES = {
    1: "Snowmelt-dominated floods",
    2: "Recent precipitation-dominated floods",
    3: "Excess soil moisture-dominated floods",
}
PHYSICAL_LABELS = {
    1: "Snow water equivalent (mm)",
    2: "Precipitation (mm/day)",
    3: "Soil moisture index",
}


def load_summaries(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    profiles = pd.read_csv(directory / "physical_attribution_profiles_60d.csv")
    counts = pd.read_csv(directory / "paired_event_counts.csv")
    required = {"class", "lag_day", "physical_median", "physical_q25", "physical_q75",
                "P_median", "T_median"}
    if missing := required - set(profiles.columns):
        raise ValueError(f"60-day profiles lack columns: {sorted(missing)}")
    if counts.loc[counts["class"] == 1, "physical_variable"].iloc[0] != SWE:
        raise ValueError("C1 must contain raw daily SWE, not the old melt proxy")
    return profiles, counts


def load_event_curves(assignments: Path, directory: Path, counts: pd.DataFrame
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    events = pd.read_csv(assignments, dtype={"event_id": str}).sort_values(
        "array_index"
    ).reset_index(drop=True)
    with np.load(directory / "physical_event_curves_60d.npz", allow_pickle=False) as cached:
        ids, physical, attribution = cached["event_id"], cached["physical"], cached["attribution"]
    if not np.array_equal(events["event_id"].to_numpy(dtype=str), ids):
        raise ValueError("60-day cache and event assignments do not match")
    if physical.shape != (len(events), SHORT_DAYS) or attribution.shape != (
        len(events), SHORT_DAYS, 2
    ):
        raise ValueError("Unexpected 60-day cache shape")
    classes = events["new_class"].to_numpy(dtype=int)
    for cluster in (1, 2, 3):
        observed = np.isfinite(physical[classes == cluster]).any(axis=1).sum()
        expected = counts.loc[counts["class"] == cluster, "n_paired_events"].iloc[0]
        if observed != expected:
            raise ValueError(f"C{cluster} event count differs from 60-day summary")
    return classes, physical, attribution


def extract_long_curves(
    events: pd.DataFrame, eligible: np.ndarray, caravan_dir: Path,
) -> np.ndarray:
    curves = np.full((len(events), LONG_DAYS), np.nan, dtype=np.float32)
    selected = events.loc[eligible & events["new_class"].isin((1, 3))]
    files = caravan_files(caravan_dir, set(selected["basin_id"]))
    for basin_id, basin_events in selected.groupby("basin_id", sort=True):
        daily = read_daily(files[basin_id])
        wetness = physical_series(daily)[3] if (basin_events["new_class"] == 3).any() else None
        for row in basin_events.itertuples(index=False):
            dates = pd.date_range(end=pd.Timestamp(row.peak_date), periods=LONG_DAYS, freq="D")
            series = daily[SWE] if row.new_class == 1 else wetness
            curves[int(row.array_index)] = series.reindex(dates).to_numpy(dtype=np.float32)
    return curves


def summarize_long_curves(events: pd.DataFrame, eligible: np.ndarray,
                          curves: np.ndarray) -> pd.DataFrame:
    rows = []
    classes = events["new_class"].to_numpy(dtype=int)
    for cluster in (1, 3):
        selected = curves[eligible & (classes == cluster)]
        for index, lag in enumerate(range(LONG_DAYS, 0, -1)):
            finite = selected[:, index]
            finite = finite[np.isfinite(finite)]
            rows.append({
                "class": cluster, "lag_day": lag, "physical_n": len(finite),
                "physical_median": float(np.median(finite)) if len(finite) else np.nan,
                "physical_q25": float(np.quantile(finite, .25)) if len(finite) else np.nan,
                "physical_q75": float(np.quantile(finite, .75)) if len(finite) else np.nan,
            })
    return pd.DataFrame(rows)


def load_or_build_long(
    events: pd.DataFrame, eligible: np.ndarray, physical60: np.ndarray,
    caravan_dir: Path | None, output_dir: Path, reuse_cache: bool,
) -> tuple[np.ndarray, pd.DataFrame]:
    cache_path = output_dir / "physical_event_curves_720d.npz"
    profile_path = output_dir / "physical_profiles_720d.csv"
    if reuse_cache:
        with np.load(cache_path, allow_pickle=False) as cached:
            if not np.array_equal(cached["event_id"], events["event_id"].to_numpy(dtype=str)):
                raise ValueError("720-day cache does not match current event assignments")
            curves = cached["physical"]
        profiles = pd.read_csv(profile_path)
    else:
        if caravan_dir is None:
            raise ValueError("--caravan-dir is required unless --reuse-cache is set")
        curves = extract_long_curves(events, eligible, caravan_dir)
        profiles = summarize_long_curves(events, eligible, curves)
    if curves.shape != (len(events), LONG_DAYS):
        raise ValueError(f"Unexpected 720-day cache shape: {curves.shape}")
    selected = eligible & events["new_class"].isin((1, 3)).to_numpy()
    if not np.allclose(curves[selected, -SHORT_DAYS:], physical60[selected],
                       rtol=0, atol=1e-6, equal_nan=True):
        raise ValueError("Last 60 physical days do not match the saved 60-day cache")
    if not reuse_cache:
        np.savez_compressed(cache_path, event_id=events["event_id"].to_numpy(dtype=str),
                            physical=curves)
        profiles.to_csv(profile_path, index=False)
    return curves, profiles


def add_event_cloud(ax: plt.Axes, x: np.ndarray, curves: np.ndarray,
                    color: str, alpha: float, linewidth: float) -> None:
    segments = np.empty((len(curves), len(x), 2), dtype=np.float32)
    segments[:, :, 0] = x
    segments[:, :, 1] = curves
    ax.add_collection(LineCollection(
        segments, colors=color, alpha=alpha, linewidths=linewidth,
        rasterized=True, zorder=1,
    ))


def make_figure(
    profiles60: pd.DataFrame, profiles720: pd.DataFrame, counts: pd.DataFrame,
    classes=None, physical60=None, physical720=None, attribution=None,
) -> tuple[plt.Figure, list[dict]]:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": BODY_FONT_SIZE,
        "axes.labelsize": BODY_FONT_SIZE,
        "axes.titlesize": HEADER_FONT_SIZE,
        "xtick.labelsize": BODY_FONT_SIZE,
        "ytick.labelsize": BODY_FONT_SIZE,
        "legend.fontsize": BODY_FONT_SIZE,
        "axes.linewidth": .75,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(6.65, 9.56), facecolor="white")
    rows = fig.add_gridspec(3, 1, left=.11, right=.89, top=.966, bottom=.045, hspace=.42)
    audit = []
    for position, cluster in enumerate((1, 2, 3)):
        long = cluster in (1, 3)
        days = LONG_DAYS if long else SHORT_DAYS
        selected = (profiles720 if long else profiles60).loc[
            lambda frame: frame["class"] == cluster
        ].sort_values("lag_day", ascending=False)
        x = selected["lag_day"].to_numpy(dtype=int)
        if not np.array_equal(x, np.arange(days, 0, -1)):
            raise ValueError(f"C{cluster} physical profile does not cover 1..{days}")
        show_events = classes is not None
        if show_events:
            mask = (classes == cluster) & np.isfinite(physical60).any(axis=1)
            curves = (physical720 if long else physical60)[mask]
            attributed = attribution[mask]
        pair = rows[position].subgridspec(2, 1, height_ratios=[1.0, .67], hspace=.42)
        physical_ax = fig.add_subplot(pair[0])
        attr_ax = fig.add_subplot(pair[1])
        n = counts.loc[counts["class"] == cluster, "n_paired_events"].iloc[0]
        heading_x = physical_ax.get_position().x0
        heading_y = physical_ax.get_position().y1 + .009
        fig.text(heading_x, heading_y, f"({chr(96 + cluster)})",
                 ha="left", va="bottom", fontsize=9, fontweight="bold")
        fig.text(heading_x, heading_y,
                 f"{CLASS_NAMES[cluster]} · n = {int(n):,}",
                 transform=offset_copy(fig.transFigure, fig=fig, x=16, units="points"),
                 ha="left", va="bottom", fontsize=HEADER_FONT_SIZE,
                 fontweight="normal")

        # The archive contains quantiles. Individual traces require a full run.
        if cluster == 2:
            physical_ax.fill_between(
                x, selected["physical_q25"].to_numpy(float),
                selected["physical_q75"].to_numpy(float),
                color="#8A929B", alpha=.18, linewidth=0, zorder=0,
            )
        else:
            physical_ax.axvspan(.5, 60.5, facecolor="#79B9E2", alpha=.32,
                                edgecolor="#708C9E", linewidth=.5, zorder=1.5)
        if show_events:
            if cluster == 2:
                add_event_cloud(physical_ax, x, curves, "#697583", .0118, .28)
            else:
                add_event_cloud(physical_ax, x, curves, "#9AA5B0", .018, .23)
        physical_ax.plot(x, selected["physical_median"].to_numpy(float),
                         color="#303943", lw=1.75, zorder=2)
        physical_ax.set_ylabel(PHYSICAL_LABELS[cluster], labelpad=6)
        if cluster == 1:
            physical_ax.set_ylim(0, 200)
            physical_ax.set_yticks([0, 50, 100, 150, 200])
        elif cluster == 3:
            physical_ax.set_ylim(0, 1)
            physical_ax.set_yticks([0, .2, .4, .6, .8, 1.0])
        else:
            physical_ax.set_ylim(0, 61.55)
            physical_ax.set_yticks([0, 20, 40, 60])
        if show_events:
            finite = curves[np.isfinite(curves)]
            lower, upper = physical_ax.get_ylim()
            audit.append({
                "class": cluster, "physical_window_days": days,
                "n_events": len(curves), "n_event_days": len(finite),
                "physical_n_at_lag_720": int(np.isfinite(curves[:, 0]).sum()) if long else None,
                "physical_n_at_lag_1": int(np.isfinite(curves[:, -1]).sum()),
                "axis_min": lower, "axis_max": upper,
                "clipped_event_days": int(((finite < lower) | (finite > upper)).sum()),
            })

        attr_lines = []
        x_attr = np.arange(SHORT_DAYS, 0, -1)
        selected_attr = profiles60.loc[profiles60["class"] == cluster].sort_values(
            "lag_day", ascending=False
        )
        for feature_index, (feature, color) in enumerate(
            (("P", "#2F5FBF"), ("T", "#D73A33"))
        ):
            background = "#A9C0EA" if feature == "P" else "#EEC0BB"
            if show_events:
                add_event_cloud(attr_ax, x_attr, attributed[:, :, feature_index],
                                background, .017, .24)
            line, = attr_ax.plot(x_attr, selected_attr[f"{feature}_median"].to_numpy(float),
                                 color=color, lw=1.75, zorder=2)
            attr_lines.append(line)
        # Clip only the view. The median includes every eligible event.
        limit = .05 if cluster == 1 else .30
        attr_ax.set_ylim(0, limit)
        attr_ax.set_yticks([0, limit / 2, limit])
        attr_ax.yaxis.tick_right()
        attr_ax.yaxis.set_label_position("right")
        attr_ax.set_ylabel("Absolute attribution share", labelpad=6)
        if position == 0:
            attr_ax.legend(attr_lines, ["Precipitation", "Air temperature"],
                           loc="upper left", bbox_to_anchor=(.015, .96),
                           ncol=2, frameon=False, handlelength=2)

        physical_ax.set_xlim(days, 1 - .015 * days)
        physical_ax.set_xticks([720, 540, 360, 180, 60, 1] if long else [60, 45, 30, 15, 1])
        physical_ax.set_xlabel("Calendar day (1 = peak date)", labelpad=1)
        attr_ax.set_xlim(SHORT_DAYS, .1)
        attr_ax.set_xticks([60, 45, 30, 15, 1])
        attr_ax.set_xlabel("Input lag (1 = peak date)", labelpad=1)
        for ax in (physical_ax, attr_ax):
            ax.tick_params(length=3)
            for spine in ax.spines.values():
                spine.set_color("#66707A")
        physical_ax.spines["bottom"].set_visible(False)
        attr_ax.spines["top"].set_visible(False)

    return fig, audit


def plot_profiles(directory, output):
    """Redraw the medians and rainfall IQR without daily arrays."""
    short, counts = load_summaries(directory)
    long = pd.read_csv(directory / "physical_profiles_720d.csv")
    fig, _ = make_figure(short, long, counts)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "figure_3_profiles.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, default=PROJECT_DIR /
                        "outputs/classified/"
                        "process_reclassified_event_assignments.csv")
    parser.add_argument("--input-dir", type=Path, default=STAGE_DIR / "outputs_daily_swe_v5")
    parser.add_argument("--caravan-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=STAGE_DIR / "outputs_long_720d")
    parser.add_argument("--reuse-cache", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    events = pd.read_csv(args.assignments, dtype={"basin_id": str, "event_id": str})
    events["basin_id"] = events["basin_id"].str.zfill(8)
    events = events.sort_values("array_index").reset_index(drop=True)
    if not np.array_equal(events["array_index"].to_numpy(), np.arange(len(events))):
        raise ValueError("Event array_index is not contiguous")
    profiles60, counts = load_summaries(args.input_dir)
    classes, physical60, attribution = load_event_curves(args.assignments, args.input_dir, counts)
    eligible = np.isfinite(physical60).any(axis=1)
    physical720, profiles720 = load_or_build_long(
        events, eligible, physical60, args.caravan_dir, args.output_dir, args.reuse_cache,
    )
    fig, audit = make_figure(profiles60, profiles720, counts, classes,
                             physical60, physical720, attribution)
    stem = args.output_dir / "physical_context_stacked_720d_manuscript"
    # Faint rasterized event traces need the same resolution in vector exports.
    for suffix, kwargs in ((".png", {"dpi": 400}), (".pdf", {"dpi": 400}),
                           (".svg", {"dpi": 400}),
                           (".tiff", {"dpi": 600,
                                      "pil_kwargs": {"compression": "tiff_lzw"}})):
        fig.savefig(stem.with_suffix(suffix), bbox_inches="tight", **kwargs)
    plt.close(fig)
    pd.DataFrame(audit).to_csv(args.output_dir / "physical_context_720d_manuscript_qa.csv",
                               index=False)
    (args.output_dir / "physical_context_720d_manuscript_metadata.json").write_text(
        json.dumps({"long_days": LONG_DAYS, "attribution_steps": SHORT_DAYS,
                    "long_classes": [1, 3], "precipitation_class_days": SHORT_DAYS,
                    "long_window_missing_day_policy": "keep eligible 60-day events; missing daily values remain NaN",
                    "long_window_source": "daily Caravan SWE and monthly-percentile soil wetness",
                    "c2_style": "event cloud plus IQR",
                    "c3_style": "event cloud and median",
                    "swe_display_range_mm": [0, 200],
                    "soil_wetness_display_range_percentile": [0, 1],
                    "font_family": "Arial with Helvetica/DejaVu Sans fallback",
                    "font_sizes_pt": {"body": BODY_FONT_SIZE,
                                      "headers": HEADER_FONT_SIZE, "panel_labels": 9},
                    "physical_attribution_panel_hspace": 0.42,
                    "pdf_svg_raster_layer_dpi": 400,
                    "n_events": len(events)},
                   indent=2), encoding="utf-8",
    )
    print(pd.DataFrame(audit).to_string(index=False))
    print(f"Saved: {stem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
