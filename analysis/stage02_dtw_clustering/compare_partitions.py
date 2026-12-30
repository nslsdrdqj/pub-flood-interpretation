"""Compare regional DTW fits and all six mergers on a common sample."""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def silhouette_table(distances, k3, k4):
    from sklearn.metrics import silhouette_score

    # Merge labels on the same events and distances. No refitting occurs here.
    rows = []
    for name, merged, labels in [
        ("fitted_k3", "not_applicable", k3), ("fitted_k4", "none", k4),
        *(("posthoc_k4_to_k3", f"C{i}+C{j}", np.where(k4 == j, i, k4))
          for i, j in combinations(range(1, 5), 2))
    ]:
        score = silhouette_score(distances, labels, metric="precomputed")
        rows.append((name, merged, len(np.unique(labels)), score))
    return pd.DataFrame(rows, columns=["partition", "merged_k4_clusters", "n_clusters",
                                       "silhouette_score_dtw"])


def matched_labels(formal):
    fits = {}
    for k in (3, 4):
        path = formal / "regional" / f"k0{k}" / "assignments.csv"
        fit = pd.read_csv(path).set_index("event_id", verify_integrity=True)
        if set(fit.cluster) != set(range(1, k + 1)):
            raise ValueError(f"Unexpected labels for k={k}")
        fits[k] = fit
    if not fits[3].index.sort_values().equals(fits[4].index.sort_values()):
        raise ValueError("DTW fits do not cover the same events")
    labels = fits[4].sort_values("array_index")[["array_index", "cluster"]].rename(
        columns={"cluster": "k4"})
    if not np.array_equal(labels.array_index, np.arange(len(labels))):
        raise ValueError("Expected consecutive indices into the regional cache")
    labels["k3"] = fits[3].cluster
    sample = pd.read_csv(formal / "silhouette_sample_manifest.csv").event_id
    if len(sample) != 1000 or not sample.is_unique or not sample.isin(labels.index).all():
        raise ValueError("Expected 1,000 distinct events from both fits")
    selected = labels.loc[labels.index.isin(sample)]
    overlap = pd.crosstab(labels.k3, labels.k4).rename(
        columns=lambda k: f"k4_cluster_{k}").rename_axis("k3_cluster")
    return selected, overlap


def calculate(run, output, jobs):
    from tslearn.metrics import cdist_dtw

    formal = run / "formal"
    selected, overlap = matched_labels(formal)
    cache = run / "cache"
    ids = pd.read_csv(cache / "event_manifest.csv")
    ids = ids.loc[ids.model.eq("regional")].sort_values("array_index")
    positions = selected.array_index.to_numpy()
    if not np.array_equal(ids.event_id.to_numpy()[positions], selected.index):
        raise ValueError("The sample and attribution cache have different event orders")
    series = np.load(cache / "regional_absolute_l1_normalized.npy", mmap_mode="r")
    distances = cdist_dtw(series[positions].astype(float), n_jobs=jobs)
    scores = silhouette_table(distances, selected.k3.to_numpy(), selected.k4.to_numpy())
    centers = pd.concat([pd.read_csv(formal / "regional" / f"k0{k}" / "centroid_profiles.csv")
                         for k in (3, 4)], ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    centers[["k", "cluster", "lag_day", "P_centroid", "T_centroid"]].to_csv(
        output / "centers.csv", index=False)
    overlap.to_csv(output / "cluster_overlap.csv")
    scores.to_csv(output / "silhouette.csv", index=False)


def plot_centers(centers, output, archived):
    # These numeric cluster IDs apply to the archived fits only.
    styles = {"Mixed": ("#8054aa", "D", "-."), "Immediate": ("#00806c", "o", "-"),
              "Distributed": ("#447bc4", "s", "--"), "Lagged": ("#da5100", "^", "-")}
    order = {3: [1, 2, 3], 4: [2, 1, 3, 4]}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5), sharex=True, sharey="row")
    for row, variable in enumerate(("P", "T")):
        for col, k in enumerate((3, 4)):
            ax = axes[row, col]
            values = centers.loc[centers.k.eq(k) & centers.lag_day.le(7)]
            ids = order[k] if archived else range(1, k + 1)
            for cluster, (name, (color, symbol, line)) in zip(ids, styles.items()):
                curve = values.loc[values.cluster.eq(cluster)].sort_values("lag_day")
                if curve.lag_day.tolist() != list(range(1, 8)):
                    raise ValueError(f"Incomplete center for k={k}, cluster {cluster}")
                ax.plot(curve.lag_day, curve[f"{variable}_centroid"],
                        label=f"{cluster}  {name}" if archived else f"Cluster {cluster}",
                        color=color, marker=symbol, ls=line, ms=4, lw=1.2,
                        mfc="white" if symbol == "s" else color)
            ax.set_xlim(7.2, .8)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#e8ecf0")
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8, labelbottom=True)
            label = ("Precipitation", "Air temperature")[row]
            ax.set_title(f"({chr(97 + 2 * row + col)})   {label}   ·   k = {k}",
                         loc="left", weight="bold", fontsize=10)
            if col == 0:
                ax.set_ylabel("DTW center value", fontsize=9)
            if row == 0:
                ax.legend(loc="lower left", bbox_to_anchor=(0, 1.22), ncol=2,
                          fontsize=8, frameon=False)
            else:
                ax.set_xlabel("Lag step (1 = peak date)", fontsize=9)
    fig.subplots_adjust(top=.79, hspace=.49)
    fig.savefig(output / "figure_S2.pdf", bbox_inches="tight")
    plt.close(fig)


def render(source, output, archived=True):
    centers = pd.read_csv(source / "centers.csv")
    scores = pd.read_csv(source / "silhouette.csv")
    overlap = pd.read_csv(source / "cluster_overlap.csv", index_col=0)
    output.mkdir(parents=True, exist_ok=True)
    plot_centers(centers, output, archived)
    # Keep fit and merge scores separate so that a direct k=3 fit is unambiguous.
    scores["grouping"] = scores.partition.map({"fitted_k3": "Three-cluster fit",
                                               "fitted_k4": "Four-cluster fit"})
    merged = scores.partition.eq("posthoc_k4_to_k3")
    scores.loc[merged, "grouping"] = scores.loc[merged, "merged_k4_clusters"] + " merged"
    table = pd.concat([scores[~merged].sort_values("partition"),
                       scores[merged].sort_values("silhouette_score_dtw", ascending=False)])
    table[["grouping", "silhouette_score_dtw"]].to_csv(output / "table_S1.csv", index=False)
    overlap.div(overlap.sum(axis=0), axis=1).mul(100).to_csv(output / "percent_within_k4.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="DTW output directory containing formal/ and cache/")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dtw_refit"))
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()
    calculate(args.run, args.output_dir, args.jobs)
    render(args.output_dir, args.output_dir, archived=False)
