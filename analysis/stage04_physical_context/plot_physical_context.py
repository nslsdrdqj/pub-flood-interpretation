#!/usr/bin/env python
"""Plot class-specific Caravan conditions above matched model attributions.

Run this on the data computer where all Caravan basin CSVs are available.
The LSTM was trained on precipitation and temperature only. SWE and soil water
in this figure are external physical context, not SHAP input features.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


N_EVENTS = 46_440
N_BASINS = 370
ATTRIBUTION_DAYS = 180
DISPLAY_DAYS = 60
DATE = "date"
P = "total_precipitation_sum"
T = "temperature_2m_mean"
SWE = "snow_depth_water_equivalent_mean"
SOIL = [f"volumetric_soil_water_layer_{i}_mean" for i in (1, 2, 3)]
REQUIRED_COLUMNS = [DATE, P, T, SWE, *SOIL]
CLASS_NAMES = {
    1: "Snow-related response",
    2: "Precipitation-dominated response",
    3: "Soil-moisture-supported / lagged response",
}
PHYSICAL_COLUMNS = {
    1: "warm_swe_loss_15d_mm",
    2: "precipitation_mm_day",
    3: "antecedent_wetness_percentile",
}
PHYSICAL_LABELS = {
    1: "Warm-day SWE loss, preceding 15 d (mm)",
    2: "Precipitation (mm/day)",
    3: "Antecedent soil wetness (percentile)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--clustering-results", type=Path, required=True)
    parser.add_argument("--caravan-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-coverage", type=float, default=0.90)
    return parser.parse_args()


def load_events(assignments_path: Path, clustering_path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    events = pd.read_csv(assignments_path, dtype={"basin_id": str})
    events["basin_id"] = events["basin_id"].str.zfill(8)
    events = events.sort_values("array_index").reset_index(drop=True)
    if len(events) != N_EVENTS or events["basin_id"].nunique() != N_BASINS:
        raise ValueError("Expected 46,440 events from 370 basins")
    if not np.array_equal(events["array_index"].to_numpy(), np.arange(N_EVENTS)):
        raise ValueError("Event array_index must cover 0..46,439 in order")
    if events["event_id"].duplicated().any():
        raise ValueError("Duplicate event_id in assignments")

    with zipfile.ZipFile(clustering_path) as archive:
        model = joblib.load(io.BytesIO(archive.read("formal/regional/k04/model.joblib")))
    attribution = np.asarray(model._X_fit, dtype=np.float32)
    if attribution.shape != (N_EVENTS, ATTRIBUTION_DAYS, 2):
        raise ValueError(f"Unexpected attribution shape: {attribution.shape}")
    if not np.isfinite(attribution).all() or not np.allclose(
        attribution.sum(axis=(1, 2)), 1.0, rtol=0, atol=1e-6
    ):
        raise ValueError("Attributions must be finite and jointly L1-normalized")
    if not np.array_equal(np.asarray(model.labels_) + 1, events["cluster"].to_numpy()):
        raise ValueError("Clustering model and event assignments are misaligned")
    return events, attribution[:, -DISPLAY_DAYS:, :]


def caravan_files(directory: Path, basin_ids: set[str]) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Caravan directory does not exist: {directory}")
    found: dict[str, Path] = {}
    for path in directory.rglob("*.csv"):
        basin_id = path.stem.removeprefix("camels_").zfill(8)
        if basin_id not in basin_ids:
            continue
        if basin_id in found:
            raise ValueError(f"Duplicate Caravan file for basin {basin_id}")
        found[basin_id] = path
    missing = sorted(basin_ids - set(found))
    if missing:
        raise FileNotFoundError(f"Missing Caravan files for {len(missing)} basins: {missing[:10]}")
    return found


def read_daily(path: Path) -> pd.DataFrame:
    daily = pd.read_csv(path, usecols=lambda name: name in REQUIRED_COLUMNS)
    missing = set(REQUIRED_COLUMNS) - set(daily.columns)
    if missing:
        raise ValueError(f"{path.name} lacks columns: {sorted(missing)}")
    daily[DATE] = pd.to_datetime(daily[DATE], errors="coerce")
    if daily[DATE].isna().any() or daily[DATE].duplicated().any():
        raise ValueError(f"{path.name} contains invalid or duplicate dates")
    for column in REQUIRED_COLUMNS[1:]:
        daily[column] = pd.to_numeric(daily[column], errors="coerce")
        daily.loc[~np.isfinite(daily[column]), column] = np.nan
    daily.loc[daily[P] < 0, P] = np.nan
    daily.loc[daily[SWE] < 0, SWE] = np.nan
    for column in SOIL:
        daily.loc[~daily[column].between(0, 1), column] = np.nan
    daily = daily.set_index(DATE).sort_index()
    return daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"))


def monthly_percentile(values: pd.Series) -> pd.Series:
    return values.groupby(values.index.month).rank(method="average", pct=True)


def physical_series(daily: pd.DataFrame) -> dict[int, pd.Series]:
    # Match the prior SWE screening's warm-day (temperature > 0 C) loss proxy.
    previous_swe = daily[SWE].shift(1)
    warm_loss = (previous_swe - daily[SWE]).clip(lower=0)
    valid_pair = previous_swe.notna() & daily[SWE].notna() & daily[T].notna()
    warm_loss = warm_loss.where(valid_pair)
    warm_loss = warm_loss.mask(valid_pair & daily[T].le(0), 0.0)
    warm_loss_15d = warm_loss.rolling(15, min_periods=14).sum()

    # Same 7-day antecedent, basin-month percentile definition as the existing
    # wetness diagnostic: layer 1 and depth-weighted layers 1-3, then max.
    root_zone = (
        0.07 * daily[SOIL[0]]
        + 0.21 * daily[SOIL[1]]
        + 0.72 * daily[SOIL[2]]
    )
    surface_7d = daily[SOIL[0]].rolling(7, min_periods=7).mean().shift(1)
    root_7d = root_zone.rolling(7, min_periods=7).mean().shift(1)
    wetness = pd.concat(
        [monthly_percentile(surface_7d), monthly_percentile(root_7d)], axis=1
    ).max(axis=1, skipna=False)
    return {1: warm_loss_15d, 2: daily[P], 3: wetness}


def extract_curves(
    events: pd.DataFrame, files: dict[str, Path], minimum_coverage: float
) -> tuple[np.ndarray, pd.DataFrame]:
    if not 0 < minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be in (0, 1]")
    curves = np.full((len(events), DISPLAY_DAYS), np.nan, dtype=np.float32)
    reasons = np.full(len(events), "", dtype=object)
    for basin_id, basin_events in events.groupby("basin_id", sort=True):
        daily = read_daily(files[basin_id])
        signals = physical_series(daily)
        for row in basin_events.itertuples(index=False):
            peak_date = pd.Timestamp(row.peak_date)
            dates = pd.date_range(end=peak_date, periods=DISPLAY_DAYS, freq="D")
            values = signals[int(row.new_class)].reindex(dates).to_numpy(dtype=np.float32)
            coverage = float(np.isfinite(values).mean())
            if coverage >= minimum_coverage:
                curves[int(row.array_index)] = values
            else:
                reasons[int(row.array_index)] = f"physical_coverage_{coverage:.3f}"
    excluded = events.loc[reasons != "", ["event_id", "basin_id", "new_class"]].copy()
    excluded["reason"] = reasons[reasons != ""]
    return curves, excluded


def curve_summary(
    events: pd.DataFrame, attribution: np.ndarray, physical: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    lags = np.arange(DISPLAY_DAYS, 0, -1)
    profile_rows = []
    counts = []
    for cluster in (1, 2, 3):
        all_class = events["new_class"].to_numpy() == cluster
        eligible = all_class & np.isfinite(physical).any(axis=1)
        if not eligible.any():
            raise ValueError(f"No physical data available for C{cluster}")
        observed = physical[eligible]
        attributed = attribution[eligible]
        counts.append(
            {
                "class": cluster,
                "class_name": CLASS_NAMES[cluster],
                "n_all_events": int(all_class.sum()),
                "n_paired_events": int(eligible.sum()),
                "n_excluded": int((all_class & ~eligible).sum()),
                "physical_variable": PHYSICAL_COLUMNS[cluster],
            }
        )
        for index, lag in enumerate(lags):
            row = {"class": cluster, "lag_day": int(lag)}
            values = observed[:, index]
            finite = values[np.isfinite(values)]
            row["physical_n"] = int(len(finite))
            row["physical_median"] = float(np.median(finite)) if len(finite) else np.nan
            row["physical_q25"] = float(np.quantile(finite, .25)) if len(finite) else np.nan
            row["physical_q75"] = float(np.quantile(finite, .75)) if len(finite) else np.nan
            for feature, name in enumerate(("P", "T")):
                values = attributed[:, index, feature]
                row[f"{name}_median"] = float(np.median(values))
                row[f"{name}_q25"] = float(np.quantile(values, .25))
                row[f"{name}_q75"] = float(np.quantile(values, .75))
            profile_rows.append(row)
    return pd.DataFrame(profile_rows), pd.DataFrame(counts)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.linewidth": .7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def plot_figure(profiles: pd.DataFrame, counts: pd.DataFrame) -> plt.Figure:
    configure_style()
    fig = plt.figure(figsize=(7.2, 7.2), facecolor="white")
    grid = fig.add_gridspec(
        3, 2, left=.10, right=.98, top=.88, bottom=.12,
        hspace=.37, wspace=.32,
    )
    x = np.arange(DISPLAY_DAYS, 0, -1)
    fig.text(.26, .94, "Model attribution", color="#27313B", ha="center", fontsize=10, fontweight="bold")
    fig.text(.74, .94, "CARAVAN physical context", color="#27313B", ha="center", fontsize=10, fontweight="bold")
    for position, cluster in enumerate((1, 2, 3)):
        selected = profiles[profiles["class"] == cluster].sort_values("lag_day", ascending=False)
        if not np.array_equal(selected["lag_day"].to_numpy(), x):
            raise ValueError("Profile lags are not aligned")
        attr_ax = fig.add_subplot(grid[position, 0])
        physical_ax = fig.add_subplot(grid[position, 1], sharex=attr_ax)
        stats = counts.loc[counts["class"] == cluster].iloc[0]
        fig.text(
            .10, attr_ax.get_position().y1 + .036,
            f"C{cluster}  {CLASS_NAMES[cluster]}  ·  "
            f"{int(stats.n_paired_events):,}/{int(stats.n_all_events):,} paired events",
            ha="left", va="bottom", fontsize=8.0, fontweight="bold",
        )
        name, color = ("T", "#D73A33") if cluster == 1 else ("P", "#2F5FBF")
        attr_ax.set_title(
            f"{('Temperature' if name == 'T' else 'Precipitation')} attribution",
            loc="left", fontsize=7.5, pad=4,
        )
        physical_ax.set_title(
            ("SWE melt proxy" if cluster == 1 else
             "Observed precipitation" if cluster == 2 else
             "Antecedent soil wetness"),
            loc="left", fontsize=8.0, fontweight="bold", pad=5,
        )
        physical_ax.fill_between(
            x, selected["physical_q25"].to_numpy(float),
            selected["physical_q75"].to_numpy(float),
            color="#9DA4AD", alpha=.28, linewidth=0,
        )
        physical_ax.plot(x, selected["physical_median"], color="#353C45", lw=1.5)
        physical_ax.set_ylabel(PHYSICAL_LABELS[cluster], fontsize=7.1)
        if cluster == 3:
            physical_ax.set_ylim(0, 1)
        else:
            ymax = float(np.nanmax(selected["physical_q75"].to_numpy(float)))
            physical_ax.set_ylim(0, max(1.0, ymax * 1.15))
        attr_ax.fill_between(
            x, selected[f"{name}_q25"].to_numpy(float),
            selected[f"{name}_q75"].to_numpy(float),
            color=color, alpha=.18, linewidth=0,
        )
        attr_ax.plot(x, selected[f"{name}_median"], color=color, lw=1.7)
        attr_ax.set_ylim(0, .5)
        attr_ax.set_yticks([0, .25, .5])
        attr_ax.set_ylabel(f"{name} |attribution|", fontsize=7.1)
        for ax in (physical_ax, attr_ax):
            ax.set_xlim(DISPLAY_DAYS, -3)
            ax.set_xticks([60, 45, 30, 15, 1])
            ax.tick_params(labelbottom=position == 2)
            ax.grid(axis="y", color="#E2E5E9", linewidth=.45)
            ax.tick_params(labelsize=6.5)
            for spine in ax.spines.values():
                spine.set_color("#66707A")

    attr_ax.set_xlabel("Days before flood peak (1 = peak day)", fontsize=8)
    physical_ax.set_xlabel("Days before flood peak (1 = peak day)", fontsize=8)
    fig.text(
        .5, .055,
        "Lines: event medians; shaded bands: event IQR. Physical curves are CARAVAN data, not attribution.",
        ha="center", va="bottom", fontsize=6.6, color="#555E68",
    )
    fig.text(
        .5, .029,
        "C1 uses warm-day SWE loss; C3 uses basin-month soil-wetness percentile. "
        "Only P and T entered the LSTM.",
        ha="center", va="bottom", fontsize=6.5, color="#555E68",
    )
    return fig


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    events, attribution = load_events(args.assignments, args.clustering_results)
    files = caravan_files(args.caravan_dir, set(events["basin_id"]))
    physical, excluded = extract_curves(events, files, args.minimum_coverage)
    profiles, counts = curve_summary(events, attribution, physical)
    profiles.to_csv(args.output_dir / "physical_attribution_profiles_60d.csv", index=False)
    counts.to_csv(args.output_dir / "paired_event_counts.csv", index=False)
    excluded.to_csv(args.output_dir / "excluded_physical_events.csv", index=False)
    np.savez_compressed(
        args.output_dir / "physical_event_curves_60d.npz",
        event_id=events["event_id"].to_numpy(dtype=str),
        physical=physical,
        attribution=attribution,
    )
    fig = plot_figure(profiles, counts)
    stem = args.output_dir / "physical_context_and_model_attribution_60d"
    fig.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    (args.output_dir / "figure_qa.json").write_text(
        json.dumps(
            {
                "n_events": len(events),
                "n_basins": len(files),
                "paired_events_by_class": counts.to_dict(orient="records"),
                "minimum_physical_coverage": args.minimum_coverage,
                "excluded_physical_events": len(excluded),
                "physical_signal_definition": PHYSICAL_COLUMNS,
                "soil_percentile_reference": "within basin and calendar month, full available Caravan record",
                "attribution": "jointly L1-normalized absolute P/T model attribution over 180 days",
                "display_days": DISPLAY_DAYS,
                "swe_and_soil_are_model_inputs": False,
            },
            indent=2, ensure_ascii=False,
        ), encoding="utf-8",
    )
    print(counts.to_string(index=False))
    print(f"Outputs: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
