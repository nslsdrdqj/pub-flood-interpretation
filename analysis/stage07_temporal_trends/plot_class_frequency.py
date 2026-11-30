"""Summarize the three reclassified flood-event types by water year.

The annual curves are drawn continuously across the two reciprocal Test periods.
The two periods still use different models and basin-specific Q95 thresholds,
so the joined curves are descriptive, not evidence of a homogeneous trend.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    ROOT
    / "outputs/classified"
    / "process_reclassified_event_assignments.csv"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs"
CLASS_NAMES = {
    1: "C1  Snow-related",
    2: "C2  Precipitation-dominated",
    3: "C3  Soil-moisture-supported / lagged",
}
COLORS = {1: "#7956A9", 2: "#2868AD", 3: "#A66B32"}
PERIODS = {
    "late_to_early": (1981, 1995),
    "early_to_late": (1996, 2010),
}


def load_events(path: Path) -> tuple[pd.DataFrame, int]:
    frame = pd.read_csv(path, dtype={"basin_id": str, "event_id": str})
    required = {"event_id", "scenario", "basin_id", "peak_date", "new_class"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError("Event file is empty or has missing required values")
    if frame.event_id.duplicated().any():
        raise ValueError("Duplicate event_id values")
    if frame.duplicated(["scenario", "basin_id", "peak_date"]).any():
        raise ValueError("Duplicate basin/date events within a scenario")
    frame["basin_id"] = frame.basin_id.str.zfill(8)
    frame["peak_date"] = pd.to_datetime(frame.peak_date, errors="raise")
    frame["new_class"] = pd.to_numeric(frame.new_class, errors="raise").astype(int)
    if set(frame.new_class) != set(CLASS_NAMES):
        raise ValueError(f"Expected classes 1, 2, 3; found {sorted(set(frame.new_class))}")
    if set(frame.scenario) != set(PERIODS):
        raise ValueError(f"Unexpected scenarios: {sorted(set(frame.scenario))}")
    frame["water_year"] = frame.peak_date.dt.year + (frame.peak_date.dt.month >= 10)
    basin_sets = [set(part.basin_id) for _, part in frame.groupby("scenario")]
    if basin_sets[0] != basin_sets[1]:
        raise ValueError("The two Test periods do not contain the same basin set")
    for scenario, (first, last) in PERIODS.items():
        observed = set(frame.loc[frame.scenario == scenario, "water_year"])
        expected = set(range(first, last + 1))
        if observed != expected:
            raise ValueError(
                f"{scenario}: expected water years {first}..{last}; found {sorted(observed)}"
            )
    return frame, len(basin_sets[0])


def summarize(events: pd.DataFrame, n_basins: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    years = pd.Index(range(1981, 2011), name="water_year")
    classes = pd.Index(CLASS_NAMES, name="class_id")
    index = pd.MultiIndex.from_product([years, classes])
    counts = events.groupby(["water_year", "new_class"]).size()
    counts.index = counts.index.set_names(["water_year", "class_id"])
    annual = counts.reindex(index, fill_value=0).rename("n_events").reset_index()
    annual["scenario"] = np.where(
        annual.water_year <= 1995, "late_to_early", "early_to_late"
    )
    annual["class_name"] = annual.class_id.map(CLASS_NAMES)
    annual["n_basins"] = n_basins
    annual["events_per_100_basins"] = annual.n_events * 100 / n_basins
    annual["total_events"] = annual.groupby("water_year").n_events.transform("sum")
    annual["event_share"] = annual.n_events / annual.total_events
    active = events.groupby("water_year").basin_id.nunique()
    annual["basins_with_at_least_one_event"] = annual.water_year.map(active).astype(int)
    annual = annual[
        [
            "water_year", "scenario", "class_id", "class_name", "n_events",
            "n_basins", "events_per_100_basins", "total_events", "event_share",
            "basins_with_at_least_one_event",
        ]
    ]
    # WY1981 starts before a 365-row input history exists (first classified
    # event: 1980-12-30). Keep its observed count but do not use it to define
    # the Late→Early reference mean.
    comparable = annual.loc[annual.water_year != 1981]
    period = (
        comparable.groupby(["scenario", "class_id", "class_name"], as_index=False)
        .agg(
            n_events_excluding_1981=("n_events", "sum"),
            n_years_excluding_1981=("water_year", "nunique"),
            mean_events_per_100_basins_per_year=("events_per_100_basins", "mean"),
            mean_annual_event_share=("event_share", "mean"),
        )
    )
    period["pooled_event_share_excluding_1981"] = (
        period.n_events_excluding_1981
        / period.groupby("scenario").n_events_excluding_1981.transform("sum")
    )
    return annual, period


def summarize_daily(events: pd.DataFrame, n_basins: int) -> pd.DataFrame:
    dates = pd.date_range("1980-10-01", "2010-09-30", freq="D", name="date")
    index = pd.MultiIndex.from_product([dates, pd.Index(CLASS_NAMES, name="class_id")])
    counts = events.groupby(["peak_date", "new_class"]).size()
    counts.index = counts.index.set_names(["date", "class_id"])
    daily = counts.reindex(index, fill_value=0).rename("n_events").reset_index()
    daily["class_name"] = daily.class_id.map(CLASS_NAMES)
    daily["n_basins"] = n_basins
    # No model prediction was available before the first 365-row input window.
    # Do not report these leading days as observed zero-event days.
    first_event = events.peak_date.min()
    daily.loc[daily.date < first_event, "n_events"] = np.nan
    daily["events_per_100_basins_per_day"] = daily.n_events * 100 / n_basins
    for window_days in (90, 360):
        daily[f"mean_daily_events_per_100_basins_{window_days}d"] = (
            daily.groupby("class_id")["events_per_100_basins_per_day"]
            .transform(lambda values: values.rolling(window_days, min_periods=window_days).mean())
        )
        daily[f"n_events_{window_days}d_total"] = (
            daily.groupby("class_id")["n_events"]
            .transform(lambda values: values.rolling(window_days, min_periods=window_days).sum())
        )
    return daily


def style_axes(ax: plt.Axes) -> None:
    ax.set_xlim(1980.6, 2010.4)
    ax.grid(axis="y", color="#DDE2E8", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#66717D")
    ax.tick_params(colors="#39424C")
    ax.set_xticks([1981, 1985, 1990, 1995, 2000, 2005, 2010])


def style_daily_axes(ax: plt.Axes) -> None:
    ax.set_xlim(pd.Timestamp("1980-10-01"), pd.Timestamp("2010-09-30"))
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", color="#DDE2E8", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#66717D")
    ax.tick_params(colors="#39424C")


def save_figure(fig: plt.Figure, output: Path, stem: str) -> None:
    fig.savefig(output / f"{stem}.svg")
    fig.savefig(output / f"{stem}.pdf")
    fig.savefig(output / f"{stem}.png", dpi=600)
    fig.savefig(output / f"{stem}.tiff", dpi=600)


def plot_frequency(annual: pd.DataFrame, output: Path) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 10,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 1, figsize=(11.2, 8.2), sharex=True)
    for ax, class_id in zip(axes, CLASS_NAMES):
        sub = annual.loc[annual.class_id == class_id]
        color = COLORS[class_id]
        ax.plot(
            sub.water_year,
            sub.n_events,
            "-o",
            color=color,
            linewidth=1.8,
            markersize=4.2,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )
        style_axes(ax)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Flood peaks / water year")
        ax.set_title(CLASS_NAMES[class_id], loc="left", fontweight="bold", color=color, pad=6)
    axes[-1].set_xlabel("Water year (1 October–30 September)")
    axes[-1].tick_params(axis="x", labelbottom=True)
    fig.suptitle("Annual frequency of three flood-response classes", fontweight="bold", fontsize=15, y=0.985)
    fig.text(0.5, 0.015,
             "Dots = annual totals across all 370 basins. WY1981 is incomplete because of the 365-day model warm-up.",
             ha="center", color="#58636F", fontsize=9)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.93, bottom=0.09, hspace=0.38)
    save_figure(fig, output, "flood_class_annual_frequency")
    plt.close(fig)


def plot_daily(daily: pd.DataFrame, output: Path, *, rolling_days: int | None) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11.2, 8.2), sharex=True)
    field = (
        f"n_events_{rolling_days}d_total"
        if rolling_days else "n_events"
    )
    for ax, class_id in zip(axes, CLASS_NAMES):
        part = daily.loc[daily.class_id == class_id]
        ax.plot(
            part.date, part[field], color=COLORS[class_id],
            linewidth=1.5 if rolling_days else 0.55,
            alpha=0.95 if rolling_days else 0.42,
            rasterized=rolling_days is None,
        )
        style_daily_axes(ax)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(
            f"Flood peaks in {rolling_days} days" if rolling_days else "Flood peaks / day"
        )
        ax.set_title(CLASS_NAMES[class_id], loc="left", fontweight="bold",
                     color=COLORS[class_id], pad=6)
    axes[-1].set_xlabel("Peak date")
    axes[-1].tick_params(axis="x", labelbottom=True)
    if rolling_days:
        title = f"Total flood peaks in each trailing {rolling_days}-day window"
        note = f"Each point is the total across all 370 basins in the preceding {rolling_days} days; initial incomplete windows are blank."
        stem = f"flood_class_rolling_{rolling_days}d_total"
    else:
        title = "Daily counts of classified flood peaks"
        note = "Each point is the number of basin flood peaks on that date; missing initial warm-up days are not zero-filled."
        stem = "flood_class_daily_counts"
    fig.suptitle(title, fontweight="bold", fontsize=15, y=0.985)
    fig.text(0.5, 0.015, note, ha="center", color="#58636F", fontsize=9)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.93, bottom=0.09, hspace=0.38)
    save_figure(fig, output, stem)
    plt.close(fig)


def plot_composition(annual: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 4.3))
    pivot = annual.pivot(index="water_year", columns="class_id", values="event_share")
    bottom = np.zeros(len(pivot))
    for class_id in CLASS_NAMES:
        values = pivot[class_id].to_numpy()
        ax.bar(pivot.index, values, width=0.83, bottom=bottom, color=COLORS[class_id],
               label=CLASS_NAMES[class_id], linewidth=0)
        bottom += values
    style_axes(ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of classified flood events")
    ax.set_xlabel("Water year (1 October–30 September)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False, fontsize=9)
    ax.set_title("Annual composition of flood-response classes", fontweight="bold", pad=42)
    fig.text(0.5, 0.015,
             "Shares are conditional on classified events; 1981 is incomplete because of the 365-day model warm-up.",
             ha="center", color="#58636F", fontsize=9)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.80, bottom=0.19)
    save_figure(fig, output, "flood_class_annual_composition")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    events, n_basins = load_events(args.assignments)
    annual, period = summarize(events, n_basins)
    daily = summarize_daily(events, n_basins)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    annual.to_csv(args.output_dir / "annual_class_frequency.csv", index=False)
    period.to_csv(args.output_dir / "period_class_summary.csv", index=False)
    daily.to_csv(args.output_dir / "daily_class_frequency.csv", index=False)
    plot_frequency(annual, args.output_dir)
    plot_composition(annual, args.output_dir)
    plot_daily(daily, args.output_dir, rolling_days=None)
    plot_daily(daily, args.output_dir, rolling_days=90)
    plot_daily(daily, args.output_dir, rolling_days=360)
    metadata = {
        "source": str(args.assignments.resolve()),
        "n_events": int(len(events)),
        "n_basins": n_basins,
        "water_year_definition": "1 October through 30 September, labeled by ending year",
        "periods": {key: list(years) for key, years in PERIODS.items()},
        "event_rate_denominator": "the ancillary per-100-basin CSV columns use the same 370 selected basins each year; all plotted frequencies are total event counts",
        "warmup_boundary": "WY1981 is plotted but excluded from period means; the first classified event is 1980-12-30 after the 365-day input-window warm-up",
        "event_selection": "observed-Q95 POT, >=15-day peak separation, successfully attributed events",
        "important_caveat": "Q95 thresholds were fitted independently per basin and Test period; the two periods also use different trained models.",
        "zero_event_basin_years": "included in the fixed-basin denominator, but cannot be distinguished from unavailable observations without daily-Q coverage",
        "figure_semantics": "water-year total event counts, daily total counts, trailing-window total counts, and class share among classified events",
        "visual_presentation": "annual curves joined across 1995/1996 without a displayed period boundary; this does not remove the underlying method difference",
        "daily_counts": "classified basin flood peaks by peak_date; all calendar days retained; dates before the first available peak are NA, not zero",
        "daily_smoothing": "trailing 90-day and 360-day sums of raw event counts, each requiring a full window of available days; earlier per-100-basin means remain in CSV for reproducibility",
    }
    (args.output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Events: {len(events):,}; basins: {n_basins}; water years: 1981–2010")
    print(period.to_string(index=False))
    print(f"Outputs: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
