#!/usr/bin/env python
"""Mean observed flood peaks, with the retained frequency figure's layout."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Ellipse, Polygon
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import shapefile


STAGE = Path(__file__).resolve().parent
CLASS_NAMES = {1: "Snowmelt-dominated floods", 2: "Recent precipitation-dominated floods",
               3: "Excess soil moisture-dominated floods"}
CLASS_COLORS = {1: "#7956A9", 2: "#2868AD", 3: "#A66B32"}
CLASS_MIN_EVENTS = {1: 20, 2: 40, 3: 20}
EXPECTED_COUNTS = {1: 6650, 2: 30328, 3: 9462}
CFS_TO_MM_DAY_PER_KM2 = 2.4465755455488
SWATCHES = ["#012C61", "#185BA3", "#287FBB", "#5AA4CC", "#98C9E1",
            "#CAE3EE", "#ECF3F8", "#F7F7F7", "#FCECE3", "#FDD7BF",
            "#F6AC88", "#E1775B", "#C83E38", "#A70021", "#670019"]


def normalize_ids(series: pd.Series) -> pd.Series:
    ids = series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    if not ids.str.fullmatch(r"\d{1,8}").all():
        raise ValueError("Invalid basin ID")
    return ids.str.zfill(8)


def load_assignments(path: Path) -> pd.DataFrame:
    events = pd.read_csv(path, dtype={"basin_id": str})
    required = {"event_id", "basin_id", "scenario", "peak_date", "new_class"}
    if not required.issubset(events.columns) or events[list(required)].isna().any().any():
        raise ValueError("Assignments have missing required columns or values")
    events["basin_id"] = normalize_ids(events.basin_id)
    events["peak_date"] = pd.to_datetime(events.peak_date, errors="raise")
    events["new_class"] = pd.to_numeric(events.new_class, errors="raise").astype(int)
    if events.event_id.duplicated().any() or events.duplicated(["basin_id", "peak_date"]).any():
        raise ValueError("Duplicate physical flood events")
    counts = events.groupby("new_class").size().to_dict()
    if len(events) != 46440 or events.basin_id.nunique() != 370 or counts != EXPECTED_COUNTS:
        raise ValueError("Assignments must match the retained 370-basin/46,440-event population")
    if set(events.scenario) != {"early_to_late", "late_to_early"}:
        raise ValueError("Both reciprocal time scenarios are required")
    events["water_year"] = events.peak_date.dt.year + (events.peak_date.dt.month >= 10)
    expected_scenario = np.where(events.water_year >= 1996, "early_to_late", "late_to_early")
    if not events.water_year.between(1981, 2010).all() or not (events.scenario == expected_scenario).all():
        raise ValueError("Unexpected event years or scenario/date mismatch")
    return events


def load_peak_table(path: Path) -> pd.DataFrame:
    peaks = pd.read_csv(path, dtype={"basin_id": str})
    if "observed_peak_mm_day" not in peaks.columns:
        raise ValueError("Peak table needs observed_peak_mm_day; generic Q units are not assumed")
    if "event_id" not in peaks:
        if not {"scenario", "basin_id", "peak_date"}.issubset(peaks):
            raise ValueError("Peak table needs event_id or scenario/basin_id/peak_date")
        peaks["basin_id"] = normalize_ids(peaks.basin_id)
        dates = pd.to_datetime(peaks.peak_date, errors="raise").dt.strftime("%Y-%m-%d")
        peaks["event_id"] = peaks.scenario.astype(str) + "|" + peaks.basin_id + "|" + dates
    if peaks.event_id.isna().any() or peaks.event_id.duplicated().any():
        raise ValueError("Peak table has missing or duplicate event IDs")
    peaks["observed_peak_mm_day"] = pd.to_numeric(peaks.observed_peak_mm_day, errors="raise")
    values = peaks.observed_peak_mm_day.to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Observed flood peaks must be finite and positive")
    return peaks[["event_id", "observed_peak_mm_day"]]


def read_daily_q(path: Path) -> pd.DataFrame:
    """Original sourceData Q is cfs, converted using area_gages2 in km²."""
    data = pd.read_csv(path, usecols=["date", "Q", "area_gages2"])
    data["date"] = pd.to_datetime(data.date, errors="raise")
    if data.date.duplicated().any():
        raise ValueError(f"Duplicate daily dates: {path}")
    area = pd.to_numeric(data.area_gages2, errors="raise").to_numpy(float)
    if not len(area) or not np.isfinite(area).all() or area[0] <= 0 or not np.allclose(area, area[0]):
        raise ValueError(f"Invalid or changing drainage area: {path}")
    q = pd.to_numeric(data.Q, errors="raise").to_numpy(float)
    q[~np.isfinite(q) | (q < 0)] = np.nan
    data["q_mm_day"] = q * CFS_TO_MM_DAY_PER_KM2 / area[0]
    return data.set_index("date").sort_index()[["q_mm_day"]]


def peaks_from_daily(events: pd.DataFrame, directory: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    wanted = set(events.basin_id)
    files = {}
    for path in directory.rglob("*.csv"):
        if path.stem in wanted:
            if path.stem in files:
                raise ValueError(f"Duplicate sourceData file for basin {path.stem}")
            files[path.stem] = path
    missing = wanted - files.keys()
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} basin CSVs; first: {sorted(missing)[:5]}")
    peak_rows, coverage = [], []
    for index, (basin, part) in enumerate(events.groupby("basin_id", sort=True), 1):
        daily = read_daily_q(files[basin])
        selected = daily.q_mm_day.reindex(pd.DatetimeIndex(part.peak_date)).to_numpy()
        peak_rows.append(pd.DataFrame({"event_id": part.event_id.to_numpy(),
                                       "observed_peak_mm_day": selected}))
        for year in range(1981, 2011):
            dates = pd.date_range(f"{year - 1}-10-01", f"{year}-09-30")
            n = int(daily.q_mm_day.reindex(dates).notna().sum())
            coverage.append({"basin_id": basin, "water_year": year, "valid_q_days": n,
                             "expected_days": len(dates), "coverage_fraction": n / len(dates)})
        if index % 25 == 0 or index == len(wanted):
            print(f"Read observed Q: {index}/{len(wanted)} basins", flush=True)
    return pd.concat(peak_rows, ignore_index=True), pd.DataFrame(coverage)


def attach_peaks(events: pd.DataFrame, peaks: pd.DataFrame, allow_partial: bool
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    assignments = events.drop(columns=["observed_peak_mm_day"], errors="ignore")
    merged = assignments.merge(peaks, on="event_id", how="left", validate="one_to_one")
    values = merged.observed_peak_mm_day.to_numpy(float)
    merged["peak_available"] = np.isfinite(values) & (values > 0)
    audit = merged.groupby("basin_id", as_index=False).agg(
        required_events=("event_id", "size"), matched_events=("peak_available", "sum"))
    audit["complete_basin"] = audit.required_events == audit.matched_events
    if not audit.complete_basin.all() and not allow_partial:
        raise ValueError(f"Only {int(audit.matched_events.sum()):,}/{len(events):,} peaks matched. "
                         "Full figures require every event; provide complete original sourceData.")
    basins = set(audit.loc[audit.complete_basin, "basin_id"])
    selected = merged.loc[merged.basin_id.isin(basins)].drop(columns="peak_available").copy()
    if selected.empty:
        raise ValueError("No basin has a complete set of observed event peaks")
    return selected, audit


def annual_tables(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = pd.MultiIndex.from_product([sorted(events.basin_id.unique()), range(1981, 2011), (1, 2, 3)],
                                      names=["basin_id", "water_year", "class_id"])
    basin = events.groupby(["basin_id", "water_year", "new_class"]).agg(
        n_events=("observed_peak_mm_day", "size"), peak_sum_mm_day=("observed_peak_mm_day", "sum"),
        mean_peak_mm_day=("observed_peak_mm_day", "mean"))
    basin.index = basin.index.set_names(index.names)
    basin = basin.reindex(index).reset_index()
    for column in ("n_events", "peak_sum_mm_day"):
        basin[column] = basin[column].fillna(0)
    basin["n_events"] = basin.n_events.astype(int)
    basin["used_for_regression"] = (basin.water_year >= 1982) & basin.mean_peak_mm_day.notna()
    pooled = basin.groupby(["water_year", "class_id"], as_index=False).agg(
        n_events=("n_events", "sum"), peak_sum_mm_day=("peak_sum_mm_day", "sum"),
        n_event_basins=("mean_peak_mm_day", "count"))
    pooled["mean_peak_mm_day"] = pooled.peak_sum_mm_day / pooled.n_events.replace(0, np.nan)
    pooled["annual_point_date"] = pd.to_datetime(pooled.water_year.astype(str) + "-09-30")
    pooled["used_for_regression"] = (pooled.water_year >= 1982) & pooled.mean_peak_mm_day.notna()
    return basin, pooled


def rolling_table(events: pd.DataFrame, start="1980-10-01", end="2010-09-30", window=360) -> pd.DataFrame:
    index = pd.MultiIndex.from_product([pd.date_range(start, end), (1, 2, 3)], names=["date", "class_id"])
    daily = events.groupby(["peak_date", "new_class"]).agg(
        n_events=("observed_peak_mm_day", "size"), peak_sum_mm_day=("observed_peak_mm_day", "sum"))
    daily.index = daily.index.set_names(index.names)
    daily = daily.reindex(index, fill_value=0).reset_index()
    # Warm-up dates are unknown, not observed zero-event dates.
    daily.loc[daily.date < events.peak_date.min(), ["n_events", "peak_sum_mm_day"]] = np.nan
    parts = []
    for _, part in daily.groupby("class_id", sort=True):
        part = part.copy()
        part["n_events_360d"] = part.n_events.rolling(window, min_periods=window).sum()
        part["peak_sum_360d_mm_day"] = part.peak_sum_mm_day.rolling(window, min_periods=window).sum()
        part["mean_peak_360d_mm_day"] = part.peak_sum_360d_mm_day / part.n_events_360d.replace(0, np.nan)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def fit_hac(years, values, maxlags=1, period_adjusted=False) -> dict:
    years, values = np.asarray(years, float), np.asarray(values, float)
    if not np.isfinite(years).all() or not np.isfinite(values).all() or not np.all(np.diff(years) > 0):
        raise ValueError("Fit requires finite values and unique increasing calendar years")
    if not np.equal(years, np.floor(years)).all() or maxlags < 0:
        raise ValueError("HAC lags require integer calendar years and a nonnegative lag")
    reference = float(years.mean())
    x = np.column_stack([np.ones(len(years)), years - reference])
    if period_adjusted:
        x = np.column_stack([x, (years >= 1996).astype(float)])
    n, k = x.shape
    if n <= k or np.linalg.matrix_rank(x) != k:
        raise ValueError("Insufficient independent annual observations for fit")
    beta = np.linalg.lstsq(x, values, rcond=None)[0]
    residual = values - x @ beta
    scores = x * residual[:, None]
    meat = scores.T @ scores
    for lag in range(1, maxlags + 1):
        later, earlier = np.where(years[:, None] - years[None, :] == lag)
        cross = scores[later].T @ scores[earlier]
        meat += (1 - lag / (maxlags + 1)) * (cross + cross.T)
    inverse = np.linalg.inv(x.T @ x)
    covariance = inverse @ meat @ inverse * n / (n - k)
    se = float(np.sqrt(max(covariance[1, 1], 0)))
    p = float(2 * stats.t.sf(abs(beta[1] / se), n - k)) if se > 0 else np.nan
    radius = stats.t.ppf(.975, n - k) * se
    return {"slope_mm_day_per_decade": float(beta[1] * 10), "p_hac_lag1": p,
            "ci95_low_mm_day_per_decade": float((beta[1] - radius) * 10),
            "ci95_high_mm_day_per_decade": float((beta[1] + radius) * 10),
            "intercept_mean_peak_mm_day": float(beta[0]), "reference_year": reference,
            "n_annual_observations": n, "fitted": x @ beta}


def bh_adjust(values) -> np.ndarray:
    values = np.asarray(values, float)
    output = np.full(values.shape, np.nan)
    indices = np.flatnonzero(np.isfinite(values))
    if not len(indices):
        return output
    order = indices[np.argsort(values[indices])]
    adjusted = values[order] * len(order) / np.arange(1, len(order) + 1)
    output[order] = np.minimum(np.minimum.accumulate(adjusted[::-1])[::-1], 1)
    return output


def compute_trends(basin: pd.DataFrame, pooled: pd.DataFrame,
                   class_min_events: dict[int, int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    minimums = CLASS_MIN_EVENTS if class_min_events is None else class_min_events
    if set(minimums) != {1, 2, 3} or any(
        not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 1
        for value in minimums.values()
    ):
        raise ValueError("Class minimums must contain three positive integer event counts")
    rows = []
    for (basin_id, c), part in basin.groupby(["basin_id", "class_id"], sort=True):
        valid = part.loc[part.used_for_regression].sort_values("water_year")
        count = int(part.loc[part.water_year >= 1982, "n_events"].sum())
        row = {"basin_id": basin_id, "class_id": c, "n_events_1982_2010": count,
               "n_annual_observations": len(valid), "status": "insufficient_data",
               "slope_mm_day_per_decade": np.nan, "p_hac_lag1": np.nan,
               "ci95_low_mm_day_per_decade": np.nan, "ci95_high_mm_day_per_decade": np.nan}
        if count == 0:
            row["status"] = "no_class_events"
        elif count >= minimums[c] and len(valid) >= 3:
            if np.ptp(valid.mean_peak_mm_day.to_numpy()) < 1e-12:
                row.update(status="constant_intensity", slope_mm_day_per_decade=0.,
                           ci95_low_mm_day_per_decade=0., ci95_high_mm_day_per_decade=0.)
            else:
                fit = fit_hac(valid.water_year, valid.mean_peak_mm_day)
                fit.pop("fitted")
                row.update(fit, status="estimated")
        rows.append(row)
    mapped = pd.DataFrame(rows)
    mapped["q_bh_all_basin_class_tests"] = bh_adjust(mapped.p_hac_lag1)
    rows = []
    pooled["fitted_mean_peak_mm_day"] = np.nan
    for c, part in pooled.groupby("class_id", sort=True):
        valid = part.loc[part.used_for_regression].sort_values("water_year")
        fit = fit_hac(valid.water_year, valid.mean_peak_mm_day)
        pooled.loc[valid.index, "fitted_mean_peak_mm_day"] = fit.pop("fitted")
        row = {"class_id": c, **fit}
        for lag in (2, 3):
            row[f"p_hac_lag{lag}"] = fit_hac(valid.water_year, valid.mean_peak_mm_day, lag)["p_hac_lag1"]
        step = fit_hac(valid.water_year, valid.mean_peak_mm_day, period_adjusted=True)
        row["period_adjusted_slope_mm_day_per_decade"] = step["slope_mm_day_per_decade"]
        row["period_adjusted_p_hac_lag1"] = step["p_hac_lag1"]
        rows.append(row)
    overall = pd.DataFrame(rows)
    overall["q_bh_three_classes"] = bh_adjust(overall.p_hac_lag1)
    return mapped, overall


def legend_ring(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    diameter = height * .95
    return Ellipse((width / 2 - xdescent, height / 2 - ydescent), diameter, diameter)


def draw_figure(mapped, pooled, daily, overall, coordinates, states_path, output, preview_note,
                color_limits=None, pdf_pages=None, pooled_basin_counts=None):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 7, "axes.titlesize": 9, "axes.labelsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black",
                         "ytick.color": "black", "svg.fonttype": "none", "pdf.fonttype": 42,
                         "legend.frameon": False})
    points = mapped.merge(coordinates, on="basin_id", how="left", validate="many_to_one")
    if points[["gauge_lon", "gauge_lat"]].isna().any().any():
        raise ValueError("Missing basin coordinates")
    with shapefile.Reader(str(states_path)) as reader:
        fields = [field[0] for field in reader.fields[1:]]
        if "NAME" not in fields:
            raise ValueError("State shapefile lacks the NAME field")
        name_index = fields.index("NAME")
        shapes = [reader.shape(index) for index, record in enumerate(reader.records())
                  if str(record[name_index]) not in {"Alaska", "Hawaii", "Puerto Rico"}]
    cmap = LinearSegmentedColormap.from_list("reference_red_white_blue", SWATCHES, N=257)
    # Match figure 4_1: 182.88 x 190.5 mm, or 7.2 x 7.5 inches.
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.5),
                             gridspec_kw={"width_ratios": [1.08, 1]})
    color_audit = []
    for i, c in enumerate((1, 2, 3)):
        left, right = axes[i]
        for shape in shapes:
            vertices = np.asarray(shape.points)
            boundaries = list(shape.parts) + [len(vertices)]
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                left.add_patch(Polygon(vertices[start:end], closed=True, facecolor="#F3F4F5",
                                       edgecolor="#9AA0A8", linewidth=.42, zorder=1))
        part = points.loc[points.class_id == c]
        colored = part.loc[part.status == "estimated"]
        neutral = part.loc[part.status != "estimated"]
        limit = (color_limits[c] if color_limits is not None else
                 float(np.percentile(np.abs(colored.slope_mm_day_per_decade), 95)) if len(colored) else 1.)
        limit = max(limit, 1e-8)
        left.scatter(neutral.gauge_lon, neutral.gauge_lat, s=11, facecolors="white",
                     edgecolors="#888888", linewidths=.4, zorder=3)
        left.scatter(colored.gauge_lon, colored.gauge_lat, s=11, c=colored.slope_mm_day_per_decade,
                     cmap=cmap, norm=Normalize(-limit, limit, clip=True), edgecolors="#555555",
                     linewidths=.15, zorder=4)
        for row in colored.loc[colored.p_hac_lag1 < .05].itertuples():
            left.add_patch(Ellipse((row.gauge_lon, row.gauge_lat), 1.48, 1.184, facecolor="none",
                                  edgecolor="black", linewidth=.35, linestyle=(0, (4, 3)), zorder=5))
        left.set(xlim=(-125, -66), ylim=(24, 50), xticks=[], yticks=[])
        left.set_aspect(1.25)
        for spine in left.spines.values():
            spine.set_visible(False)
        left.set_title(f"({chr(97 + i * 2)})", loc="left", fontsize=9, fontweight="bold", pad=7)
        left.annotate(CLASS_NAMES[c], xy=(0, 1), xycoords="axes fraction", xytext=(16, 7),
                      textcoords="offset points", fontsize=7, fontweight="normal", va="baseline")
        color_ax = left.inset_axes([.08, -.11, .84, .045])
        bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=Normalize(-limit, limit), cmap=cmap),
                           cax=color_ax, orientation="horizontal", extend="both", extendrect=True,
                           ticks=[-limit, 0, limit])
        bar.set_ticklabels([f"{v:.2f}" for v in (-limit, 0, limit)])
        bar.set_label("Trend (mm d⁻¹ decade⁻¹)", fontsize=7, labelpad=2,
                      fontfamily=["Arial", "DejaVu Sans"])
        bar.ax.xaxis.set_label_position("top")
        bar.ax.tick_params(labelsize=7, length=2, pad=2)
        bar.outline.set_linewidth(.4)
        for row in part.itertuples():
            raw = row.slope_mm_day_per_decade
            color_audit.append({"basin_id": row.basin_id, "class_id": c, "raw_slope": raw,
                                "display_slope": float(np.clip(raw, -limit, limit)),
                                "color_limit": limit, "color_clipped": bool(np.isfinite(raw) and abs(raw) > limit)})
        series = daily.loc[daily.class_id == c]
        annual = pooled.loc[pooled.class_id == c]
        valid = annual.loc[annual.used_for_regression]
        incomplete = annual.loc[~annual.used_for_regression]
        right.plot(series.date, series.mean_peak_360d_mm_day, color=CLASS_COLORS[c], linewidth=1.05, alpha=.8)
        right.scatter(valid.annual_point_date, valid.mean_peak_mm_day, s=14, color=CLASS_COLORS[c],
                      edgecolors="white", linewidths=.4, zorder=4)
        right.scatter(incomplete.annual_point_date, incomplete.mean_peak_mm_day, s=14,
                      facecolors="white", edgecolors=CLASS_COLORS[c], linewidths=.7, zorder=4)
        right.plot(valid.annual_point_date, valid.fitted_mean_peak_mm_day, color="#252B33", linewidth=1.25, linestyle="--")
        row = overall.loc[overall.class_id == c].iloc[0]
        annotation = f"Slope = {row.slope_mm_day_per_decade:+.2f} mm/day per decade; p = {row.p_hac_lag1:.3f}"
        if pooled_basin_counts is not None:
            annotation += f"\nn = {pooled_basin_counts[c]} basins"
        right.text(.03, .95, annotation,
                   transform=right.transAxes, va="top", fontsize=7)
        maximum = max(float(series.mean_peak_360d_mm_day.max()), float(annual.mean_peak_mm_day.max()),
                      float(valid.fitted_mean_peak_mm_day.max()))
        right.set(ylim=(0, maximum * 1.22), xlim=(pd.Timestamp("1980-10-01"), pd.Timestamp("2011-02-01")))
        right.xaxis.set_major_locator(mdates.YearLocator(10))
        right.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        right.tick_params(labelbottom=i == 2, labelsize=7)
        right.set_ylabel("Mean observed peak\nstreamflow (mm d⁻¹)", fontsize=7,
                         fontfamily=["Arial", "DejaVu Sans"])
        right.grid(axis="y", color="#E3E7EB", linewidth=.5)
        right.set_axisbelow(True)
        right.spines[["top", "right"]].set_visible(False)
        right.spines[["left", "bottom"]].set_color("#69737E")
        right.set_title(f"({chr(98 + i * 2)})", loc="left", fontsize=9, fontweight="bold", pad=7)
        right.annotate(CLASS_NAMES[c], xy=(0, 1), xycoords="axes fraction", xytext=(16, 7),
                       textcoords="offset points", fontsize=7, fontweight="normal", va="baseline")
    axes[-1, 1].set_xlabel("Year", fontsize=7)
    fig.subplots_adjust(left=.025, right=.985, bottom=.18, top=.96, wspace=.32, hspace=.35)
    axes[0, 0].legend(handles=[Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="#888888",
                                markersize=np.sqrt(11), label="Insufficient / no events"),
                        Ellipse((0, 0), 1, 1, facecolor="none", edgecolor="black", linewidth=.35,
                                linestyle=(0, (4, 3)), label="Dashed rings: p < 0.05")],
               handler_map={Ellipse: HandlerPatch(patch_func=legend_ring)},
               loc="lower left", bbox_to_anchor=(-.044, .0065), ncol=1, fontsize=7, handletextpad=.35,
               borderaxespad=0, labelspacing=.4, borderpad=.15, frameon=True,
               facecolor="white", edgecolor="none", framealpha=1)
    axes[0, 1].legend(handles=[Line2D([], [], color="#737D89", linewidth=1.1, label="360-day mean peak streamflow"),
                        Line2D([], [], marker="o", color="#737D89", linestyle="none", markersize=3.8,
                               label="Annual mean (water year)"),
                        Line2D([], [], color="#252B33", linestyle="--", linewidth=1.25, label="Linear trend")],
               loc="lower right", bbox_to_anchor=(.99, .01), fontsize=7, handlelength=2, labelcolor="black",
               borderaxespad=0, labelspacing=.15, borderpad=.15, frameon=True,
               facecolor="white", edgecolor="none", framealpha=1)
    if preview_note:
        fig.text(.5, .035, preview_note, ha="center", fontsize=7, color="black")
    # Traceability tables contain slope CIs; no undefined event-level uncertainty band is drawn.
    save_options = {} if preview_note else {"bbox_inches": matplotlib.transforms.Bbox.from_bounds(
        0, 7.5 - 472.08 / 72, 7.2, 472.08 / 72)}
    fig.savefig(output / "flood_mean_intensity_trends.png", dpi=600, facecolor="white", **save_options)
    if pdf_pages is None:
        fig.savefig(output / "flood_mean_intensity_trends.pdf", dpi=600, facecolor="white", **save_options)
    else:
        pdf_pages.savefig(fig, facecolor="white", **save_options)
    fig.savefig(output / "flood_mean_intensity_trends.svg", dpi=600, facecolor="white", **save_options)
    plt.close(fig)
    return pd.DataFrame(color_audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, default=STAGE.parents[1] / "data/flood_events.csv")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--events-table", type=Path)
    source.add_argument("--daily-dir", type=Path)
    parser.add_argument("--allow-partial-preview", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=STAGE / "outputs")
    args = parser.parse_args()
    events = load_assignments(args.assignments)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    coverage = pd.DataFrame()
    events_table = args.events_table
    if events_table is None and args.daily_dir is None:
        cached_peaks = STAGE.parents[1] / "data/flood_events.csv"
        if cached_peaks.is_file():
            events_table = cached_peaks
    if events_table:
        peaks = load_peak_table(events_table)
        source_kind = "observed_peak_mm_day event table"
        if events_table.name == "observed_peak_events_46440.csv":
            coverage_path = events_table.parent / "recovered_daily_q_coverage.csv"
            if coverage_path.is_file():
                coverage = pd.read_csv(coverage_path, dtype={"basin_id": str})
    else:
        candidates = [STAGE.parent.parent / "sourceData", STAGE.parent.parent / "data/camels_merged"]
        directory = args.daily_dir or next((p for p in candidates if p.is_dir()), None)
        if directory is None:
            raise FileNotFoundError("Original sourceData unavailable; pass --daily-dir or --events-table")
        peaks, coverage = peaks_from_daily(events, directory)
        source_kind = "original Q in cfs converted using area_gages2"
    selected, audit = attach_peaks(events, peaks, args.allow_partial_preview)
    partial = len(selected) != len(events)
    note = (f"Subset preview: {selected.basin_id.nunique()}/370 basins; {len(selected):,}/46,440 events"
            if partial else "")
    basin, pooled = annual_tables(selected)
    daily = rolling_table(selected)
    mapped, overall = compute_trends(basin, pooled)
    coordinates = pd.read_csv(STAGE / "data/basin_coordinates.csv", dtype={"basin_id": str})
    coordinates["basin_id"] = normalize_ids(coordinates.basin_id)
    colors = draw_figure(mapped, pooled, daily, overall, coordinates,
                         STAGE.parents[1] / "data/map/gz_2010_us_040_00_500k.shp", output, note)
    tables = {"event_intensity_source": selected, "peak_matching_audit": audit,
              "basin_annual_mean_intensity": basin, "pooled_annual_mean_intensity": pooled,
              "rolling_360d_mean_intensity": daily,
              "basin_mean_intensity_trends": mapped,
              "pooled_mean_intensity_trends": overall, "map_color_display_values": colors}
    if not coverage.empty:
        tables["daily_q_coverage_audit"] = coverage
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    metadata = {"analysis": "arithmetic mean of observed event daily peak flow; mm/day",
                "partial_preview": partial, "preview_note": note,
                "n_events": len(selected), "n_basins": selected.basin_id.nunique(),
                "full_population_events": 46440, "full_population_basins": 370,
                "selected_class_counts": selected.groupby("new_class").size().to_dict(),
                "assignments_sha256": hashlib.sha256(args.assignments.read_bytes()).hexdigest(),
                "peak_table_sha256": hashlib.sha256(events_table.read_bytes()).hexdigest() if events_table else None,
                "source_kind": source_kind, "cfs_to_mm_day_per_km2": CFS_TO_MM_DAY_PER_KM2,
                "daily_q_coverage_audited": not coverage.empty,
                "annual_mean": "sum of event observed peaks / number of events; absent class-year is NA",
                "pooled_weight": "events equally weighted; not equal weighting of basin means",
                "time_series": "360-day trailing arithmetic mean line, water-year arithmetic mean points, OLS/HAC trend fitted only to annual points",
                "rolling_windows_computed": True,
                "rolling_mean": "sum of peaks / event count over trailing 360 calendar days, including current day; full windows only",
                "fit_years": [1982, 2010], "excluded_fit_year": 1981,
                "class_min_events": CLASS_MIN_EVENTS, "technical_min_event_years": 3,
                "p_method": "annual OLS; calendar-lag Newey-West/Bartlett HAC lag1; n/(n-2); two-sided t(df=n-2)",
                "q_families": "all finite basin-class p together; pooled three classes separately",
                "rings": "raw p < 0.05", "color": "per-class symmetric absolute-slope 95th percentile; display clipping only",
                "uncertainty": "slope 95% intervals exported in trend tables; no event-independence CI on means",
                "typography": {"font": "Arial, Helvetica, DejaVu Sans", "body_pt": 7, "title_pt": 7, "title_weight": "normal", "panel_pt": 9, "panel_weight": "bold"},
                "render_style": {"reference": "flood frequency trend figure",
                                 "state_fill": "#F3F4F5", "state_edge": "#9AA0A8", "state_linewidth_pt": .42,
                                 "figure_inches": [7.2, 7.5], "png_dpi": 600,
                                 "full_population_export_inches": [7.2, 472.08 / 72],
                                 "legends": "first map lower left; first series lower right; 7 pt; no data rescaling",
                                 "subplots": {"left": .025, "right": .985, "bottom": .18, "top": .96,
                                              "wspace": .32, "hspace": .35}},
                "caveats": "Existing classified catalog only. Period-specific Q95, different attribution models, selected basin population, variable contributing basins and unaudited/partial daily coverage can affect apparent trends. No climate attribution. Period-indicator sensitivity does not repair selection changes.",
                "software": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                             "matplotlib": matplotlib.__version__}}
    (output / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(output), "n_events": len(selected), "n_basins": selected.basin_id.nunique(),
                      "partial_preview": partial}, ensure_ascii=False))
    print(overall[["class_id", "slope_mm_day_per_decade", "p_hac_lag1", "q_bh_three_classes"]].to_string(index=False))


if __name__ == "__main__":
    main()
