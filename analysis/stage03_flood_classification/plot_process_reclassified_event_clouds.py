#!/usr/bin/env python
"""Reassign the old mixed class with process diagnostics and redraw the 3-class figure.

The fitted DTW solution is not changed. Only events in the previously merged C1
are relabelled using the existing SWE and remaining-event diagnostics:

* snowmelt / rain-on-snow -> new C1;
* strong / moderate rainfall -> new C2;
* rainfall on wet soil / antecedent wetness -> new C3;
* weak-snow, unresolved, and data-limited events remain in C1.

Original C2 and C3 events retain their labels. Representative curves are the
pointwise medians of all event curves after reassignment (not refitted DTW
centroids), which keeps this diagnostic figure transparent and reproducible.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D


EXPECTED_EVENTS = 46_440
EXPECTED_BASINS = 370
WINDOW_LENGTH = 180
DISPLAY_DAYS = 60
K4_TO_OLD_MERGED = {1: 2, 2: 1, 3: 2, 4: 3}
CLASS_ORDER = (1, 2, 3)
CLASS_NAMES = {
    1: "Snow-related response",
    2: "Precipitation-dominated response",
    3: "Soil-moisture-supported / lagged response",
}
FEATURE_HEADINGS = ("Precipitation attribution", "Temperature attribution")
COLORS = ("#2F5FBF", "#D73A33")
EVENT_COLORS = ("#C8D5F0", "#F3C8C4")

SNOW_RETAIN = {"snowmelt_dominated", "rain_on_snow_mixed"}
PRECIP_TO_C2 = {"strong_rainfall_signal", "moderate_rainfall_signal"}
SOIL_TO_C3 = {"rainfall_on_wet_soil_signal", "antecedent_wetness_signal"}
RESIDUAL_RETAIN = {"weak_snow_background", "unresolved_low_signal"}
EXPECTED_NEW_COUNTS = {1: 6650, 2: 30328, 3: 9462}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clustering-results", type=Path, required=True)
    parser.add_argument("--swe-results", type=Path, required=True)
    parser.add_argument("--remaining-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--y-max",
        type=float,
        default=1.0,
        help="Shared upper y-axis limit (default: 1.0).",
    )
    return parser.parse_args()


def read_diagnostic_csv(path: Path, member: str, usecols: list[str]) -> pd.DataFrame:
    # The pipeline writes directories. Earlier runs stored the same files in ZIPs.
    if path.is_dir():
        return pd.read_csv(path / member, usecols=usecols)
    with zipfile.ZipFile(path) as archive:
        return pd.read_csv(archive.open(member), usecols=usecols)


def load_clustering(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    with zipfile.ZipFile(path) as archive:
        assignments = pd.read_csv(
            archive.open("formal/regional/k04/assignments.csv"),
            dtype={"basin_id": str},
        ).sort_values("array_index")
        model = joblib.load(io.BytesIO(archive.read("formal/regional/k04/model.joblib")))
    assignments = assignments.reset_index(drop=True)
    assignments["basin_id"] = assignments["basin_id"].str.zfill(8)
    sequences = np.asarray(model._X_fit, dtype=np.float32)

    if not np.array_equal(assignments["array_index"].to_numpy(), np.arange(len(assignments))):
        raise ValueError("array_index is not contiguous from zero")
    if sequences.shape != (len(assignments), WINDOW_LENGTH, 2):
        raise ValueError(f"Unexpected attribution shape: {sequences.shape}")
    if len(assignments) != EXPECTED_EVENTS or assignments["basin_id"].nunique() != EXPECTED_BASINS:
        raise ValueError("Expected 46,440 events from 370 basins")
    if assignments["event_id"].duplicated().any():
        raise ValueError("Duplicate event_id values in clustering assignments")
    if not np.isfinite(sequences).all() or (sequences < 0).any():
        raise ValueError("Attribution arrays contain invalid values")
    if not np.allclose(sequences.sum(axis=(1, 2)), 1.0, rtol=0, atol=1e-6):
        raise ValueError("Attribution arrays are not jointly L1-normalized")
    return assignments, sequences


def build_reclassification(
    assignments: pd.DataFrame,
    swe_results: Path,
    remaining_results: Path,
) -> pd.DataFrame:
    swe = read_diagnostic_csv(
        swe_results,
        "mixed_events_swe_screening.csv",
        ["event_id", "swe_screen_category"],
    )
    remaining = read_diagnostic_csv(
        remaining_results,
        "remaining_mixed_event_diagnostics.csv",
        ["event_id", "remaining_mechanism_category"],
    )
    for name, frame in (("SWE", swe), ("remaining", remaining)):
        if frame["event_id"].duplicated().any():
            raise ValueError(f"Duplicate event_id values in {name} diagnostics")

    result = assignments.copy()
    result["original_class"] = result["cluster"].map(K4_TO_OLD_MERGED)
    if result["original_class"].isna().any():
        raise ValueError("Unexpected k=4 cluster label")
    result = result.merge(swe, on="event_id", how="left", validate="one_to_one")
    result = result.merge(remaining, on="event_id", how="left", validate="one_to_one")

    old_c1 = result["original_class"].eq(1)
    if result.loc[old_c1, "swe_screen_category"].isna().any():
        raise ValueError("Some original-C1 events are absent from SWE screening")
    if set(swe["event_id"]) != set(result.loc[old_c1, "event_id"]):
        raise ValueError("SWE screening events do not exactly match original C1")

    # Physical refinement updates the mixed attribution group only.
    result["new_class"] = result["original_class"].astype(int)
    result["reassignment_reason"] = "original_class_retained"

    snow_mask = old_c1 & result["swe_screen_category"].isin(SNOW_RETAIN)
    result.loc[snow_mask, "new_class"] = 1
    result.loc[snow_mask, "reassignment_reason"] = result.loc[
        snow_mask, "swe_screen_category"
    ]

    precip_mask = old_c1 & result["remaining_mechanism_category"].isin(PRECIP_TO_C2)
    result.loc[precip_mask, "new_class"] = 2
    result.loc[precip_mask, "reassignment_reason"] = result.loc[
        precip_mask, "remaining_mechanism_category"
    ]

    soil_mask = old_c1 & result["remaining_mechanism_category"].isin(SOIL_TO_C3)
    result.loc[soil_mask, "new_class"] = 3
    result.loc[soil_mask, "reassignment_reason"] = result.loc[
        soil_mask, "remaining_mechanism_category"
    ]

    residual_mask = old_c1 & result["remaining_mechanism_category"].isin(RESIDUAL_RETAIN)
    result.loc[residual_mask, "new_class"] = 1
    result.loc[residual_mask, "reassignment_reason"] = result.loc[
        residual_mask, "remaining_mechanism_category"
    ]

    # Events with limited physical data retain their original assignment.
    insufficient_mask = old_c1 & result["swe_screen_category"].eq("insufficient_data")
    result.loc[insufficient_mask, "new_class"] = 1
    result.loc[insufficient_mask, "reassignment_reason"] = "insufficient_data"

    resolved = snow_mask | precip_mask | soil_mask | residual_mask | insufficient_mask
    unresolved_old_c1 = old_c1 & ~resolved
    if unresolved_old_c1.any():
        examples = result.loc[
            unresolved_old_c1,
            ["event_id", "swe_screen_category", "remaining_mechanism_category"],
        ].head()
        raise ValueError(f"Unmapped original-C1 events:\n{examples.to_string(index=False)}")

    result["original_class_name"] = result["original_class"].map(
        {1: "Mixed long-memory response", 2: "Short-term precipitation response", 3: "Two-day-lag response"}
    )
    result["new_class_name"] = result["new_class"].map(CLASS_NAMES)

    actual = result["new_class"].value_counts().sort_index().to_dict()
    if actual != EXPECTED_NEW_COUNTS:
        raise ValueError(f"Unexpected reclassified counts: {actual}; expected {EXPECTED_NEW_COUNTS}")
    if len(result) != EXPECTED_EVENTS or result["event_id"].duplicated().any():
        raise ValueError("Reclassification changed event cardinality")
    return result


def summarize(
    assignments: pd.DataFrame, sequences: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    lags = np.arange(WINDOW_LENGTH, 0, -1)
    profiles: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    representatives = np.zeros((3, WINDOW_LENGTH, 2), dtype=np.float64)

    for cluster in CLASS_ORDER:
        selected = assignments["new_class"].to_numpy() == cluster
        values = sequences[selected].astype(np.float64, copy=False)
        median = np.median(values, axis=0)
        representatives[cluster - 1] = median
        feature_totals = values.sum(axis=1)
        p_share = feature_totals[:, 0] / feature_totals.sum(axis=1)
        total_curve = values.sum(axis=2)
        share_7d = total_curve[:, lags <= 7].sum(axis=1)
        share_15d = total_curve[:, lags <= 15].sum(axis=1)
        weighted_lag = (total_curve * lags).sum(axis=1) / total_curve.sum(axis=1)

        summaries.append(
            {
                "class": cluster,
                "class_name": CLASS_NAMES[cluster],
                "n_events": int(selected.sum()),
                "event_fraction": float(selected.mean()),
                "n_basins": int(assignments.loc[selected, "basin_id"].nunique()),
                "n_early_to_late": int(
                    (assignments.loc[selected, "scenario"] == "early_to_late").sum()
                ),
                "n_late_to_early": int(
                    (assignments.loc[selected, "scenario"] == "late_to_early").sum()
                ),
                "median_P_share": float(np.median(p_share)),
                "median_T_share": float(np.median(1 - p_share)),
                "median_total_share_last_7d": float(np.median(share_7d)),
                "median_total_share_last_15d": float(np.median(share_15d)),
                "median_attribution_weighted_lag_day": float(np.median(weighted_lag)),
                "median_profile_P_peak_lag_day": int(lags[np.argmax(median[:, 0])]),
                "median_profile_T_peak_lag_day": int(lags[np.argmax(median[:, 1])]),
                "representative_method": "pointwise median of all reclassified event curves",
            }
        )

        for index, lag in enumerate(lags):
            for feature, feature_name in enumerate(("P", "T")):
                column = values[:, index, feature]
                profiles.append(
                    {
                        "class": cluster,
                        "class_name": CLASS_NAMES[cluster],
                        "lag_day": int(lag),
                        "feature": feature_name,
                        "mean": float(np.mean(column)),
                        "median": float(np.median(column)),
                        "q25": float(np.quantile(column, 0.25)),
                        "q75": float(np.quantile(column, 0.75)),
                    }
                )
    return pd.DataFrame(summaries), pd.DataFrame(profiles), representatives


def event_line_collection(x: np.ndarray, y: np.ndarray, color: str) -> LineCollection:
    x_values = np.broadcast_to(x.astype(np.float32), y.shape)
    segments = np.stack((x_values, y.astype(np.float32, copy=False)), axis=2)
    return LineCollection(
        segments,
        colors=color,
        linewidths=0.14,
        alpha=0.05,
        rasterized=True,
        zorder=1,
    )


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def plot_figure(
    assignments: pd.DataFrame,
    sequences: np.ndarray,
    representatives: np.ndarray,
    summary: pd.DataFrame,
    y_max: float,
) -> plt.Figure:
    if not np.isfinite(y_max) or y_max <= 0:
        raise ValueError("y_max must be a positive finite number")
    configure_style()
    fig, axes = plt.subplots(3, 2, figsize=(7.2047, 7.35), sharex=True)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.91, bottom=0.18, hspace=0.42, wspace=0.13)
    all_lags = np.arange(WINDOW_LENGTH, 0, -1)
    display = all_lags <= DISPLAY_DAYS
    x = all_lags[display]

    for feature, (heading, color) in enumerate(zip(FEATURE_HEADINGS, COLORS)):
        axes[0, feature].text(
            0,
            1.28,
            heading,
            transform=axes[0, feature].transAxes,
            ha="left",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=color,
        )

    labels = assignments["new_class"].to_numpy()
    for row, cluster in enumerate(CLASS_ORDER):
        selected = labels == cluster
        cluster_values = sequences[selected][:, display, :]
        stats = summary.loc[summary["class"] == cluster].iloc[0]
        axes[row, 0].text(
            0,
            1.09,
            (
                f"C{cluster}  {CLASS_NAMES[cluster]}  ·  "
                f"{stats.event_fraction:.1%} (n={int(stats.n_events):,})"
            ),
            transform=axes[row, 0].transAxes,
            ha="left",
            va="bottom",
            fontsize=7.35,
            fontweight="bold",
            bbox={"facecolor": "#EEF1F4", "edgecolor": "none", "pad": 1.5},
        )
        axes[row, 1].text(
            1,
            1.09,
            (
                f"Median P/T share: {stats.median_P_share:.1%}/{stats.median_T_share:.1%}  ·  "
                f"≤7 d: {stats.median_total_share_last_7d:.1%}"
            ),
            transform=axes[row, 1].transAxes,
            ha="right",
            va="bottom",
            fontsize=7.0,
            fontstyle="italic",
            color="#3F4650",
        )
        for feature, (color, event_color) in enumerate(zip(COLORS, EVENT_COLORS)):
            ax = axes[row, feature]
            ax.add_collection(event_line_collection(x, cluster_values[:, :, feature], event_color))
            ax.plot(
                x,
                representatives[cluster - 1, display, feature],
                color=color,
                linewidth=2.0,
                zorder=3,
            )
            ax.set_ylim(0, y_max)
            ax.set_yticks([0, y_max / 2, y_max])
            ax.set_xlim(DISPLAY_DAYS, -4)
            ax.set_xticks([60, 45, 30, 15, 1])
            ax.grid(axis="y", color="#D9DEE5", linewidth=0.45, zorder=0)
            ax.tick_params(labelsize=6.5, length=3)
            for spine in ax.spines.values():
                spine.set_color("#59616C")
                spine.set_linewidth(0.7)

    axes[-1, 0].set_xlabel("Days before flood peak", fontsize=8)
    axes[-1, 1].set_xlabel("Days before flood peak", fontsize=8)
    fig.text(
        0.025,
        0.52,
        "Normalized absolute attribution",
        rotation=90,
        rotation_mode="anchor",
        ha="center",
        va="center",
        fontsize=8.5,
    )
    fig.legend(
        [
            Line2D([0], [0], color="#8B98B8", linewidth=0.7, alpha=0.7),
            Line2D([0], [0], color="#20242A", linewidth=2.0),
        ],
        ["Individual flood events", "Reclassified-class median profile"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.083),
        ncol=2,
        frameon=False,
        fontsize=7.2,
        handlelength=2.8,
        columnspacing=2.0,
    )
    fig.text(
        0.5,
        0.011,
        (
            "All 46,440 events from 370 basins and both reciprocal time scenarios are shown.  "
            "Display: final 60 d; attribution window: 180 d.\n"
            "Only old-C1 events are process-reassigned; old C2/C3 remain unchanged. "
            f"C1 retains 615 weak-snow, unresolved, or data-limited events. Y-axis fixed to 0–{y_max:g}."
        ),
        ha="center",
        va="bottom",
        fontsize=5.45,
        color="#5B6470",
        fontstyle="italic",
    )
    return fig


def save_all(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assignments, sequences = load_clustering(args.clustering_results)
    reclassified = build_reclassification(assignments, args.swe_results, args.remaining_results)
    summary, profiles, representatives = summarize(reclassified, sequences)

    export_columns = [
        "event_id",
        "scenario",
        "cohort",
        "basin_id",
        "peak_date",
        "array_index",
        "cluster",
        "original_class",
        "original_class_name",
        "swe_screen_category",
        "remaining_mechanism_category",
        "new_class",
        "new_class_name",
        "reassignment_reason",
    ]
    reclassified[export_columns].to_csv(
        args.output_dir / "process_reclassified_event_assignments.csv", index=False
    )
    summary.to_csv(args.output_dir / "process_reclassified_class_summary.csv", index=False)
    profiles.to_csv(args.output_dir / "process_reclassified_profiles_180d.csv", index=False)
    (
        reclassified.groupby(
            ["original_class", "new_class", "reassignment_reason"], dropna=False
        )
        .size()
        .rename("n_events")
        .reset_index()
        .to_csv(args.output_dir / "reassignment_flow.csv", index=False)
    )

    fig = plot_figure(reclassified, sequences, representatives, summary, args.y_max)
    y_tag = f"{args.y_max:g}".replace(".", "p")
    stem = args.output_dir / f"process_reclassified_k3_event_clouds_60d_y0to{y_tag}"
    save_all(fig, stem)
    plt.close(fig)

    qa = {
        "figure_type": "diagnostic reclassification figure",
        "backend": "Python/matplotlib",
        "n_events": int(len(reclassified)),
        "n_basins": int(reclassified["basin_id"].nunique()),
        "original_c1_only_reassigned": True,
        "new_class_counts": {str(k): v for k, v in EXPECTED_NEW_COUNTS.items()},
        "clear_snow_to_c1": sorted(SNOW_RETAIN),
        "precipitation_to_c2": sorted(PRECIP_TO_C2),
        "soil_moisture_to_c3": sorted(SOIL_TO_C3),
        "c1_residual_retained": {
            "weak_snow_background": 62,
            "unresolved_low_signal": 420,
            "insufficient_data": 133,
            "total": 615,
        },
        "representative_method": "pointwise median of all event curves after reassignment",
        "display_days": DISPLAY_DAYS,
        "attribution_window_days": WINDOW_LENGTH,
        "y_axis": [0, args.y_max],
        "excluded_events": 0,
        "exports": ["png", "pdf", "svg", "tiff"],
    }
    (args.output_dir / f"figure_qa_y0to{y_tag}.json").write_text(
        json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(f"Outputs: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
