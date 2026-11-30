"""Combine trailing 360-day counts, water-year totals and annual-count trends.

The plotted p values test annual-count slopes, not overlapping rolling counts.
Newey-West covariance uses Bartlett weights, n/(n-k) correction and a t test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import scipy
from scipy import stats

from plot_class_frequency import (
    COLORS, DEFAULT_INPUT, DEFAULT_OUTPUT, load_events, summarize, summarize_daily,
)

DISPLAY_NAMES = {
    1: "C1  Snowmelt-dominated floods",
    2: "C2  Precipitation-dominated floods",
    3: "C3  Soil-moisture-dominated floods",
}


def fit_hac(design: np.ndarray, values: np.ndarray, maxlags: int = 1) -> dict:
    """OLS coefficients with finite-sample-corrected Newey-West inference.

    Matches statsmodels cov_hac(use_correction=True), with explicit t inference.
    Observations must be ordered at equal annual intervals.
    """
    design = np.asarray(design, dtype=float)
    values = np.asarray(values, dtype=float)
    if design.ndim != 2 or values.shape != (len(design),):
        raise ValueError("Design and response dimensions do not match")
    n, k = design.shape
    if n <= k or not 0 <= maxlags < n:
        raise ValueError("Insufficient observations or invalid HAC lag")
    if not np.isfinite(design).all() or not np.isfinite(values).all():
        raise ValueError("Regression inputs must be finite")
    if np.linalg.matrix_rank(design) != k:
        raise ValueError("Regression design must have full rank")
    inverse = np.linalg.inv(design.T @ design)
    beta = np.linalg.lstsq(design, values, rcond=None)[0]
    residual = values - design @ beta
    scores = design * residual[:, None]
    meat = scores.T @ scores
    for lag in range(1, maxlags + 1):
        cross = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (maxlags + 1)) * (cross + cross.T)
    covariance = inverse @ meat @ inverse * n / (n - k)
    se = np.sqrt(np.maximum(np.diag(covariance), 0))
    statistic = np.divide(beta, se, out=np.full(k, np.nan), where=se > 0)
    p = 2 * stats.t.sf(np.abs(statistic), df=n - k)
    radius = stats.t.ppf(0.975, df=n - k) * se
    return {"beta": beta, "covariance": covariance, "p": p,
            "ci_low": beta - radius, "ci_high": beta + radius,
            "residual": residual}


def bh_adjust(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("BH correction requires finite p values in [0, 1]")
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1].clip(0, 1)
    result = np.empty_like(p)
    result[order] = adjusted
    return result


def annual_trends(annual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep incomplete WY1981 visible, but fit only WY1982--2010."""
    source = annual.copy()
    source["display_class_name"] = source.class_id.map(DISPLAY_NAMES)
    source["annual_point_date"] = pd.to_datetime(source.water_year.astype(str) + "-09-30")
    source["used_for_regression"] = source.water_year.between(1982, 2010)
    source["fitted_annual_count"] = np.nan
    records = []
    for class_id, label in DISPLAY_NAMES.items():
        selected = source.loc[(source.class_id == class_id) & source.used_for_regression].sort_values("water_year")
        years = selected.water_year.to_numpy(dtype=float)
        if not np.array_equal(years, np.arange(1982, 2011)):
            raise ValueError("Each class must contain exactly one count for every WY1982--2010")
        y = selected.n_events.to_numpy(dtype=float)
        reference_year = float(years.mean())
        design = np.column_stack([np.ones(len(years)), years - reference_year])
        fit = fit_hac(design, y, maxlags=1)
        ordinary = stats.linregress(years, y)
        source.loc[selected.index, "fitted_annual_count"] = design @ fit["beta"]
        residual = fit["residual"]
        # The period indicator is a sensitivity check, not a second plotted trend.
        period_design = np.column_stack([design, (years >= 1996).astype(float)])
        period_fit = fit_hac(period_design, y, maxlags=1)
        record = {
            "class_id": class_id, "display_class_name": label,
            "n_annual_observations": len(years), "first_water_year": 1982,
            "last_water_year": 2010, "excluded_water_year": 1981,
            "reference_water_year": reference_year,
            "intercept_at_reference_year": fit["beta"][0],
            "slope_events_per_year": fit["beta"][1],
            "slope_events_per_decade": fit["beta"][1] * 10,
            "slope_ci95_low_per_decade": fit["ci_low"][1] * 10,
            "slope_ci95_high_per_decade": fit["ci_high"][1] * 10,
            "p_hac_lag1": fit["p"][1], "p_ordinary_ols": ordinary.pvalue,
            "r_squared": ordinary.rvalue ** 2,
            "residual_lag1_correlation": np.corrcoef(residual[1:], residual[:-1])[0, 1],
            "durbin_watson": np.sum(np.diff(residual) ** 2) / np.sum(residual ** 2),
            "period_adjusted_slope_per_decade": period_fit["beta"][1] * 10,
            "period_adjusted_p_hac_lag1": period_fit["p"][1],
        }
        for lag in (2, 3):
            record[f"p_hac_lag{lag}"] = fit_hac(design, y, maxlags=lag)["p"][1]
        records.append(record)
    result = pd.DataFrame(records)
    result["q_bh_three_classes"] = bh_adjust(result.p_hac_lag1.to_numpy())
    return result, source


def plot_combined(daily: pd.DataFrame, annual: pd.DataFrame, trends: pd.DataFrame, output: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42,
        "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black",
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.8, "legend.frameon": False,
    })
    # Two type sizes only: 10 pt panel titles, 8 pt all other text.
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.2), sharex=True)
    for panel_letter, ax, (class_id, label) in zip("abc", axes, DISPLAY_NAMES.items()):
        series = daily.loc[daily.class_id == class_id]
        points = annual.loc[annual.class_id == class_id].sort_values("water_year")
        valid = points.loc[points.used_for_regression]
        incomplete = points.loc[~points.used_for_regression]
        row = trends.loc[trends.class_id == class_id].iloc[0]
        color = COLORS[class_id]
        ax.plot(series.date, series.n_events_360d_total, color=color, linewidth=1.15, alpha=0.8)
        ax.scatter(valid.annual_point_date, valid.n_events, s=22, color=color,
                   edgecolors="white", linewidths=0.5, zorder=4)
        ax.scatter(incomplete.annual_point_date, incomplete.n_events, s=22,
                   facecolors="white", edgecolors=color, linewidths=1, zorder=4)
        ax.plot(valid.annual_point_date, valid.fitted_annual_count, color="#252B33",
                linewidth=1.4, linestyle="--", zorder=3)
        peak = max(series.n_events_360d_total.max(), points.n_events.max())
        ax.set_ylim(0, peak * 1.27)
        ax.set_xlim(pd.Timestamp("1980-10-01"), pd.Timestamp("2011-02-01"))
        ax.grid(axis="y", color="#E3E7EB", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#69737E")
        ax.tick_params(colors="black", labelsize=8)
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_ylabel("Number of flood events", fontsize=8)
        panel_title = f"({panel_letter}) {label.split('  ', 1)[1]}"
        ax.set_title(panel_title, loc="left", fontweight="bold", color="black", fontsize=10, pad=7)
        ax.text(0.02, 0.96,
                f"Trend = {row.slope_events_per_decade:+.1f} events/decade"
                f"   |   p = {row.p_hac_lag1:.3f}   |   n = 29",
                transform=ax.transAxes, ha="left", va="top", fontsize=8, color="black")
    axes[-1].set_xlabel("Year", fontsize=8)
    handles = [
        Line2D([], [], color="#737D89", linewidth=1.2, label="360-day rolling count"),
        Line2D([], [], color="#737D89", marker="o", markersize=4.2,
               linestyle="none", label="Annual count (water year)"),
        Line2D([], [], color="#252B33", linewidth=1.4, linestyle="--", label="Linear trend"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.997),
               ncol=3, fontsize=8, labelcolor="black", handlelength=2.2, columnspacing=1.6)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.93, bottom=0.075, hspace=0.40)
    stem = output / "flood_class_360d_annual_trend_manuscript"
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "annual_rolling_trend")
    args = parser.parse_args()
    events, n_basins = load_events(args.assignments)
    annual, _ = summarize(events, n_basins)
    daily = summarize_daily(events, n_basins)
    trends, source = annual_trends(annual)
    if int(annual.n_events.sum()) != len(events) or int(daily.n_events.sum()) != len(events):
        raise ValueError("Event totals were not conserved")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trends.to_csv(args.output_dir / "regression_summary.csv", index=False)
    source.to_csv(args.output_dir / "annual_trend_source_data.csv", index=False)
    daily[["date", "class_id", "n_events", "n_events_360d_total", "n_basins"]].to_csv(
        args.output_dir / "rolling_360d_source_data.csv", index=False
    )
    plot_combined(daily, source, trends, args.output_dir)
    metadata = {
        "n_events": len(events), "n_basins": n_basins,
        "source_sha256": hashlib.sha256(args.assignments.read_bytes()).hexdigest(),
        "annual_unit": "total classified events across the fixed selected basin set per October--September water year",
        "rolling_unit": "trailing 360-calendar-day total, including the plotted date; full windows only",
        "regression_exclusion": "WY1981 shown hollow but not fitted: incomplete model warm-up",
        "regression": "OLS annual count = intercept + slope * (water_year - 1996); n=29 per class",
        "p_values": "two-sided Student t, df=27, Newey-West/Bartlett lag=1, n/(n-k) small-sample covariance correction; plotted p values unadjusted",
        "multiplicity": "Benjamini--Hochberg adjustment of the three primary lag-1 p values exported as q_bh_three_classes",
        "sensitivity": "HAC lags 2 and 3, ordinary OLS, residual lag-1 correlation and Durbin--Watson; extra regression controls for a WY>=1996 period indicator",
        "decade_unit": "slope per year multiplied by 10, not decadal grouping; p value unchanged",
        "display_names": DISPLAY_NAMES,
        "figure_presentation": "manuscript edition: (a)/(b)/(c) panels, no overall title or footnotes, all text black; panel titles 10 pt, all other text 8 pt; curves and inference unchanged",
        "interpretation_limit": "User-requested dominated labels are shorthand, not verified causality. C1 includes rain--snow and unresolved events; C3 retains unverified lagged events. Q95 thresholds and models differ between the two periods, daily coverage is unaudited; trends are exploratory catalog descriptions, not climate attribution.",
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "covariance_reference": "https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html",
    }
    (args.output_dir / "trend_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(trends[["display_class_name", "slope_events_per_decade", "p_hac_lag1", "q_bh_three_classes"]].to_string(index=False))
    print(f"Outputs: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
