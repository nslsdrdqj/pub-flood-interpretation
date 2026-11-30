"""Figure 00: basin-wise mean ordinary Test NSE, map and empirical CDF.

Figure contract: describe the spatial pattern and distribution of existing
Regional-unseen performance, not a new experiment or model-selection step.
Style-only inheritance from retained figures; quantitative-grid archetype.
The display subset is explicit and all 531 original basin pairs are exported.
"""

from pathlib import Path
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import shapefile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STEM = "00_unseen_nse_performance"


def load_data(path):
    data = pd.read_csv(path, dtype={"basin_id": str})
    if len(data) != 531 or data.basin_id.nunique() != 531:
        raise ValueError("Expected 531 unique basins")
    mean_nse = (data.NSE_early_to_late + data.NSE_late_to_early) / 2
    np.testing.assert_allclose(mean_nse, data.mean_test_NSE, rtol=0, atol=1e-12)
    return data.sort_values("basin_id").reset_index(drop=True)


def summarize(values, population):
    values = np.asarray(values, dtype=float)
    return dict(population=population, n_basins=len(values),
                mean=float(np.mean(values)), median=float(np.median(values)),
                minimum=float(np.min(values)), maximum=float(np.max(values)),
                q25=float(np.quantile(values, .25)), q75=float(np.quantile(values, .75)),
                n_NSE_gt_0p5=int(np.count_nonzero(values > .5)),
                percent_NSE_gt_0p5=float(np.mean(values > .5) * 100),
                n_negative=int(np.count_nonzero(values < 0)))


def empirical_cdf(values):
    """Right-continuous ECDF with tied scores grouped, equal weight per basin."""
    x, counts = np.unique(values, return_counts=True)
    return x, np.cumsum(counts) / np.sum(counts)


def draw_states(ax):
    path = ROOT / "data/map/gz_2010_us_040_00_500k.shp"
    with shapefile.Reader(str(path)) as reader:
        name_index = [f[0] for f in reader.fields[1:]].index("NAME")
        for item in reader.iterShapeRecords():
            if item.record[name_index] in {"Alaska", "Hawaii", "Puerto Rico"}:
                continue
            points = np.asarray(item.shape.points)
            breaks = list(item.shape.parts) + [len(points)]
            for a, b in zip(breaks[:-1], breaks[1:]):
                ax.add_patch(Polygon(points[a:b], closed=True, facecolor="#F3F4F5",
                                     edgecolor="#9AA0A8", linewidth=.42, zorder=1))


def make_figure(shown, total, cutoff):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black", "axes.linewidth": .6,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
    })
    fig = plt.figure(figsize=(7.2, 2.95), facecolor="white")
    map_ax = fig.add_axes([.018, .235, .515, .65])
    cdf_ax = fig.add_axes([.655, .235, .325, .65])
    draw_states(map_ax)
    points = map_ax.scatter(shown.longitude, shown.latitude, c=shown.mean_test_NSE,
                            cmap="YlGnBu", norm=Normalize(vmin=cutoff, vmax=1),
                            s=9, edgecolors="#666666", linewidths=.18, zorder=3)
    map_ax.set(xlim=(-125, -66), ylim=(24, 50))
    map_ax.set_aspect(1.25)
    map_ax.axis("off")
    color_ax = fig.add_axes([.077, .155, .396, .041])
    cb = fig.colorbar(points, cax=color_ax, orientation="horizontal", ticks=[cutoff, 0, .5, 1])
    cb.ax.xaxis.set_label_position("top")
    cb.set_label("Mean test NSE", fontsize=7, labelpad=4, color="black")
    cb.ax.tick_params(labelsize=7, width=.6, length=2, pad=2, colors="black")
    cb.outline.set_linewidth(.5)

    x, y = empirical_cdf(shown.mean_test_NSE.to_numpy())
    # Include empty and completed tails without smoothing or changing ECDF ranks.
    xx = np.concatenate(([cutoff], x, [1.]))
    yy = np.concatenate(([0.], y, [1.]))
    cdf_ax.step(xx, yy, where="post", color="#2C6DB1", linewidth=1.45, zorder=3)
    cdf_ax.set(xlim=(cutoff, 1), ylim=(0, 1), xlabel="Mean test NSE",
               ylabel="Cumulative proportion of basins")
    cdf_ax.set_xticks([cutoff, -.5, 0, .5, 1])
    cdf_ax.set_yticks(np.linspace(0, 1, 5))
    cdf_ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    cdf_ax.tick_params(width=.6, length=2.5, pad=2)
    cdf_ax.spines[["top", "right"]].set_visible(False)
    cdf_ax.grid(axis="y", color="#DDE2E7", linewidth=.4, zorder=0)
    stats = summarize(shown.mean_test_NSE, "shown")
    # Keep the median on the same line as in the retained panel.
    cdf_ax.text(.045, .94,
                f"\nMedian NSE = {stats['median']:.3f}",
                transform=cdf_ax.transAxes, va="top", fontsize=7, linespacing=1.5)
    for x0, letter, label in [(.018, "(a)", "NSE spatial distribution of ungauged basins"),
                               (.655, "(b)", "Cumulative distribution")]:
        fig.text(x0, .945, letter, fontsize=9, fontweight="bold", ha="left", va="top")
        fig.text(x0 + .035, .94, label, fontsize=7, ha="left", va="top")
    fig.canvas.draw()
    sizes = sorted({round(t.get_fontsize(), 4) for t in fig.findobj(matplotlib.text.Text)
                    if t.get_visible() and t.get_text()})
    if sizes != [7., 9.]:
        raise ValueError(f"Unexpected visible text sizes: {sizes}")
    return fig, sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lower-nse", type=float, default=-1.,
                        help="Post-hoc display cutoff on each basin's two-direction mean")
    parser.add_argument("--source", type=Path,
                        default=ROOT / "data/source_data/nse/all_531_basins_source_data.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/nse")
    args = parser.parse_args()
    if args.lower_nse != -1:
        raise ValueError("This retained version is designed for the declared -1 cutoff")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    data = load_data(args.source)
    data["included_in_figure"] = data.mean_test_NSE >= args.lower_nse
    data["exclusion_reason"] = np.where(data.included_in_figure, "", "mean_test_NSE < -1")
    shown = data.loc[data.included_in_figure].copy()
    data.to_csv(output / "all_531_basins_source_data.csv", index=False)
    shown.to_csv(output / "plotted_514_basins.csv", index=False)
    data.loc[~data.included_in_figure].to_csv(output / "excluded_17_basins.csv", index=False)
    stats = pd.DataFrame([summarize(data.mean_test_NSE, "all_531_unfiltered"),
                          summarize(shown.mean_test_NSE, "shown_mean_NSE_ge_minus1")])
    stats.to_csv(output / "summary_statistics.csv", index=False)
    for name, group in [("all_531", data), ("shown_514", shown)]:
        x, y = empirical_cdf(group.mean_test_NSE.to_numpy())
        pd.DataFrame({"mean_test_NSE": x, "cumulative_proportion": y}).to_csv(
            output / f"cdf_{name}.csv", index=False)
    fig, sizes = make_figure(shown, len(data), args.lower_nse)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(output / f"{STEM}.{ext}", dpi=600, facecolor="white")
    plt.close(fig)
    metadata = dict(n_original=len(data), n_shown=len(shown), n_omitted=len(data)-len(shown),
                    n_shown_negative=int((shown.mean_test_NSE < 0).sum()),
                    metric="ordinary NSE = 1 - SSE/SST; no epsilon",
                    direction_aggregation="unweighted arithmetic mean of two per-basin Test NSE values",
                    model_scope="Regional-unseen; matching held-out fold for each basin",
                    cutoff="mean_test_NSE >= -1; display filter",
                    cdf_denominator=len(shown),
                    typography_pt=sizes, figure_inches=[7.2, 2.95], png_dpi=600,
                    source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                    versions={"numpy": np.__version__, "pandas": pd.__version__,
                              "matplotlib": matplotlib.__version__})
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(stats.to_string(index=False))
    print(f"Saved {STEM} (PNG/PDF/SVG); all sources and omissions retained")


if __name__ == "__main__":
    main()
