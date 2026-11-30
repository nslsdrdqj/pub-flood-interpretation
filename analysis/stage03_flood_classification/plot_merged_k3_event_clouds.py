#!/usr/bin/env python
"""Plot event clouds and representative profiles for the merged k=3 partition.

Merged classes are derived from the fitted Regional k=4 DTW solution:
  new C1 mixed long-memory       <- old C2
  new C2 short-term precipitation <- old C1 + old C3
  new C3 two-day lag             <- old C4

For unchanged classes, the fitted k=4 DTW barycenter is retained. For the
merged short-term precipitation class, the representative is an event-count-
weighted DTW barycenter of the fitted old-C1 and old-C3 barycenters. It is a
display prototype, not a newly fitted direct-k=3 cluster center.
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
from tslearn.barycenters import dtw_barycenter_averaging


WINDOW_LENGTH = 180
DISPLAY_DAYS = 60
FEATURES = ("Precipitation attribution", "Temperature attribution")
COLORS = ("#2F5FBF", "#D73A33")
EVENT_COLORS = ("#C8D5F0", "#F3C8C4")
CLASS_ORDER = (1, 2, 3)
CLASS_NAMES = {
    1: "Mixed long-memory response",
    2: "Short-term precipitation response",
    3: "Two-day-lag response",
}
OLD_TO_NEW = {1: 2, 2: 1, 3: 2, 4: 3}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_results(path: Path) -> tuple[pd.DataFrame, object]:
    with zipfile.ZipFile(path) as archive:
        assignments = pd.read_csv(
            archive.open("formal/regional/k04/assignments.csv"),
            dtype={"basin_id": str},
        )
        model = joblib.load(io.BytesIO(archive.read("formal/regional/k04/model.joblib")))
    assignments["basin_id"] = assignments["basin_id"].str.zfill(8)
    return assignments, model


def validate(assignments: pd.DataFrame, model: object) -> tuple[np.ndarray, np.ndarray]:
    sequences = np.asarray(model._X_fit, dtype=np.float32)
    centers = np.asarray(model.cluster_centers_, dtype=np.float64)
    expected = (len(assignments), WINDOW_LENGTH, 2)
    if sequences.shape != expected:
        raise ValueError(f"Unexpected sequence shape {sequences.shape}; expected {expected}")
    if centers.shape != (4, WINDOW_LENGTH, 2):
        raise ValueError(f"Unexpected center shape {centers.shape}")
    if not np.array_equal(np.asarray(model.labels_) + 1, assignments["cluster"]):
        raise ValueError("Model labels and assignments.csv are not aligned")
    if not np.isfinite(sequences).all() or not np.isfinite(centers).all():
        raise ValueError("Attribution data contain non-finite values")
    if not np.allclose(sequences.sum(axis=(1, 2)), 1.0, rtol=0, atol=1e-6):
        raise ValueError("Event attribution arrays are not jointly L1-normalized")
    if len(assignments) != 46440 or assignments["basin_id"].nunique() != 370:
        raise ValueError("Expected 46,440 events from 370 basins")
    return sequences, centers


def build_merged_labels(assignments: pd.DataFrame) -> np.ndarray:
    labels = assignments["cluster"].map(OLD_TO_NEW)
    if labels.isna().any():
        raise ValueError("The k=4 assignments contain an unexpected label")
    return labels.to_numpy(dtype=int)


def build_representatives(
    old_centers: np.ndarray, assignments: pd.DataFrame
) -> tuple[np.ndarray, dict[int, str]]:
    old_counts = assignments["cluster"].value_counts().to_dict()
    weights = np.asarray([old_counts[1], old_counts[3]], dtype=float)
    initial = (weights[0] * old_centers[0] + weights[1] * old_centers[2]) / weights.sum()
    merged = dtw_barycenter_averaging(
        np.stack([old_centers[0], old_centers[2]]),
        barycenter_size=WINDOW_LENGTH,
        init_barycenter=initial,
        max_iter=30,
        tol=1e-7,
        weights=weights,
    )
    representatives = np.stack([old_centers[1], merged, old_centers[3]])
    if not np.isfinite(representatives).all() or (representatives < 0).any():
        raise ValueError("Representative profiles contain invalid values")
    methods = {
        1: "retained fitted old-C2 DTW barycenter",
        2: "event-count-weighted DBA of fitted old-C1 and old-C3 barycenters",
        3: "retained fitted old-C4 DTW barycenter",
    }
    return representatives, methods


def build_summary(
    assignments: pd.DataFrame,
    merged_labels: np.ndarray,
    sequences: np.ndarray,
    representatives: np.ndarray,
    methods: dict[int, str],
) -> pd.DataFrame:
    lags = np.arange(WINDOW_LENGTH, 0, -1)
    rows = []
    for cluster in CLASS_ORDER:
        selected = merged_labels == cluster
        values = sequences[selected].astype(np.float64, copy=False)
        feature_totals = values.sum(axis=1)
        p_share = feature_totals[:, 0] / feature_totals.sum(axis=1)
        total_curve = values.sum(axis=2)
        share_7d = total_curve[:, lags <= 7].sum(axis=1)
        share_15d = total_curve[:, lags <= 15].sum(axis=1)
        weighted_lag = (total_curve * lags).sum(axis=1) / total_curve.sum(axis=1)
        representative = representatives[cluster - 1]
        representative_total = representative.sum()
        rows.append(
            {
                "cluster": cluster,
                "data_driven_label": CLASS_NAMES[cluster],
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
                "median_T_share": float(1 - np.median(p_share)),
                "median_total_share_last_7d": float(np.median(share_7d)),
                "median_total_share_last_15d": float(np.median(share_15d)),
                "median_attribution_weighted_lag_day": float(np.median(weighted_lag)),
                "representative_P_share": float(
                    representative[:, 0].sum() / representative_total
                ),
                "representative_T_share": float(
                    representative[:, 1].sum() / representative_total
                ),
                "representative_P_peak_lag_day": int(
                    lags[np.argmax(representative[:, 0])]
                ),
                "representative_T_peak_lag_day": int(
                    lags[np.argmax(representative[:, 1])]
                ),
                "representative_method": methods[cluster],
            }
        )
    return pd.DataFrame(rows)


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
    merged_labels: np.ndarray,
    sequences: np.ndarray,
    representatives: np.ndarray,
    summary: pd.DataFrame,
) -> plt.Figure:
    configure_style()
    fig, axes = plt.subplots(3, 2, figsize=(7.2047, 7.35), sharex=True)
    fig.subplots_adjust(
        left=0.10,
        right=0.985,
        top=0.91,
        bottom=0.18,
        hspace=0.42,
        wspace=0.13,
    )
    all_lags = np.arange(WINDOW_LENGTH, 0, -1)
    display = all_lags <= DISPLAY_DAYS
    x = all_lags[display]

    for feature, (heading, color) in enumerate(zip(FEATURES, COLORS)):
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

    for row, cluster in enumerate(CLASS_ORDER):
        selected = merged_labels == cluster
        cluster_values = sequences[selected][:, display, :]
        stats = summary.loc[summary["cluster"] == cluster].iloc[0]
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
            fontsize=7.6,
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
            fontsize=7.1,
            fontstyle="italic",
            color="#3F4650",
        )
        for feature, (color, event_color) in enumerate(zip(COLORS, EVENT_COLORS)):
            ax = axes[row, feature]
            y = cluster_values[:, :, feature]
            representative = representatives[cluster - 1, display, feature]
            ax.add_collection(event_line_collection(x, y, event_color))
            ax.plot(x, representative, color=color, linewidth=2.0, zorder=3)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.5, 1])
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
        ["Individual flood events", "Merged-class representative profile"],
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
        0.012,
        (
            "All 46,440 events from 370 basins and both reciprocal time scenarios are shown.  "
            "Display: final 60 d; clustering: full 180 d.\n"
            "C1 and C3 retain their fitted k=4 DTW barycenters; C2 uses an event-count-weighted "
            "DBA of the old C1 and C3 barycenters. Y-axis fixed to 0–1."
        ),
        ha="center",
        va="bottom",
        fontsize=5.6,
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
    assignments, model = load_results(args.results_zip)
    sequences, old_centers = validate(assignments, model)
    merged_labels = build_merged_labels(assignments)
    representatives, methods = build_representatives(old_centers, assignments)
    summary = build_summary(
        assignments, merged_labels, sequences, representatives, methods
    )

    summary.to_csv(args.output_dir / "merged_k3_cluster_driver_summary.csv", index=False)
    lags = np.arange(WINDOW_LENGTH, 0, -1)
    representative_rows = []
    for cluster in CLASS_ORDER:
        for index, lag in enumerate(lags):
            representative_rows.append(
                {
                    "cluster": cluster,
                    "class_label": CLASS_NAMES[cluster],
                    "lag_day": int(lag),
                    "P_representative": float(representatives[cluster - 1, index, 0]),
                    "T_representative": float(representatives[cluster - 1, index, 1]),
                    "representative_method": methods[cluster],
                }
            )
    pd.DataFrame(representative_rows).to_csv(
        args.output_dir / "merged_k3_representative_profiles_180d.csv", index=False
    )

    fig = plot_figure(assignments, merged_labels, sequences, representatives, summary)
    save_all(fig, args.output_dir / "merged_k3_event_clouds_and_representatives_60d")
    plt.close(fig)

    qa = {
        "core_conclusion": (
            "The merged partition separates a temperature-richer long-memory class, a broad "
            "short-term precipitation class, and a distinct two-day-lag response class."
        ),
        "figure_archetype": "quantitative grid",
        "backend": "Python/matplotlib",
        "n_events": int(len(assignments)),
        "n_basins": int(assignments["basin_id"].nunique()),
        "display_days": DISPLAY_DAYS,
        "clustering_window_days": WINDOW_LENGTH,
        "class_mapping": {"C1": [2], "C2": [1, 3], "C3": [4]},
        "representative_methods": {str(k): v for k, v in methods.items()},
        "excluded_events": 0,
        "y_axis": [0, 1],
        "exports": ["png", "pdf", "svg", "tiff"],
    }
    (args.output_dir / "merged_k3_event_clouds_qa.json").write_text(
        json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(f"Outputs: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
