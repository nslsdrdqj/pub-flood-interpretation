"""Recalculate statistics and generate figures from the supplied tables."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/source_data"


def run(script, *args):
    command = [sys.executable, str(ROOT / script), *map(str, args)]
    subprocess.run(command, cwd=ROOT, check=True)


def benchmark(output):
    import pandas as pd
    from analysis.stage05_physical_benchmark import run_benchmark as reference
    events = pd.read_csv(DATA / "benchmark/events.csv", dtype={"basin_id": str},
                         float_precision="round_trip")
    features = ["rain_avg", "rain_max3", "melt_avg", "melt_max3", "antecedent_effective_rain",
                "antecedent_soil", "longterm_rain_mean", "longterm_soil_mean"]
    labels = [reference.classify(row)[0] for row in events[features].to_dict("records")]
    if labels != events.reference.tolist():
        raise ValueError("Recomputed benchmark labels differ from the catalog")
    output.mkdir(parents=True, exist_ok=True)
    reference.save_results(events, output)
    expected = pd.read_csv(DATA / "benchmark/agreement.csv")
    pd.testing.assert_frame_equal(pd.read_csv(output / "agreement.csv"), expected)
    print(expected.to_string(index=False))


def paired_gains(frame):
    """Compute differences within basin and split before pooling for Figure 7."""
    group = ["panel", "target", "population", "role"]
    paired = frame.pivot(index=group + ["basin_id", "scenario"], columns="method",
                         values="value").dropna(subset=["Trained", "Random"])
    # Random is already the median of three complete encoder seeds.
    delta = (paired.Trained - paired.Random).rename("delta_G")
    pooled = delta.groupby(level=group)
    summary = pooled.agg(n_pairs="size", median_delta_G="median",
                         n_trained_better=lambda x: (x > 0).sum())
    summary["percent_trained_better"] = 100 * summary.n_trained_better / summary.n_pairs
    return summary.reset_index()


def probe(output):
    import matplotlib.pyplot as plt
    import pandas as pd
    from workflow.plot_unseen_probe_nse import make_figure

    frame = pd.read_csv(DATA / "state_probes/source_data.csv",
                        dtype={"basin_id": str, "variant": str}, float_precision="round_trip")
    if len(frame) != 17760 or frame.value.notna().sum() != 15630:
        raise ValueError("Unexpected state-probe sample counts")
    output.mkdir(parents=True, exist_ok=True)
    paired_gains(frame).to_csv(output / "paired_gains.csv", index=False)
    # Use the snow and soil moisture panels from the three-row layout.
    frame["panel"] = frame["source_panel"]
    fig = make_figure(frame, signed_log=True, methods=("Trained", "Random", "Mismatch"))
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})
    original = list(fig.axes)
    for index in (2, 3):
        original[index].remove()
    fig.set_size_inches(7.2, 4.5)
    grid = fig.add_gridspec(2, 2, left=.12, right=.985, bottom=.17, top=.86, hspace=.62, wspace=.40)
    for index, (ax, panel) in enumerate(zip(fig.axes, "abcd")):
        ax.set_subplotspec(grid[index // 2, index % 2])
        ax.set_ylabel("MSE reduction, G (symlog)", fontsize=7)
        ax.set_xticks([0., 1.25], ["Regional (PUB)", "Local"])
        for label in list(ax.texts):
            value = label.get_text()
            if value.startswith("n = "):
                label.remove()
            elif value in ("(a)", "(b)", "(e)", "(f)"):
                label.set_text(f"({panel})")
            else:
                label.set_text(value.replace("7-day grid", "Every 7 days")
                               .replace("Antecedent soil wetness", "Antecedent soil moisture"))
    for text, label in zip(fig.legends[0].get_texts(),
                           ["B + Trained state", "B + Random state", "B + State, cross-year mismatch"]):
        text.set_text(label)
    fig.savefig(output / "figure_7.pdf", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("types", "nse", "context", "spatial", "benchmark",
                                          "trends", "probes", "dtw", "all"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--statistics-only", action="store_true",
                        help="Skip trend rendering and recompute the annual estimates.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.target in ("types", "all"):
        from analysis.stage03_flood_classification.plot_flood_types import figure1
        figure1(ROOT / "data/flood_events.csv", output / "types")
    if args.target in ("context", "all"):
        from analysis.stage04_physical_context.plot_physical_context_720d import plot_profiles
        plot_profiles(DATA / "physical_context", output / "context")
    if args.target in ("dtw", "all"):
        from analysis.stage02_dtw_clustering.compare_partitions import render
        render(DATA / "dtw", output / "dtw")
    if args.target in ("nse", "all"):
        run("analysis/stage06_spatial_evaluation/plot_unseen_nse.py",
            "--output-dir", output / "nse")
    if args.target in ("spatial", "all"):
        run("analysis/stage06_spatial_evaluation/plot_spatial_static_attributes.py",
            "--basin-summary", DATA / "spatial/basin_spatial_summary.csv",
            "--static-table", DATA / "spatial/static_attributes_370.csv",
            "--output-dir", output / "spatial")
    if args.target in ("benchmark", "all"):
        benchmark(output / "benchmark")
    if args.target in ("trends", "all"):
        opts = ["--statistics-only"] if args.statistics_only else []
        run("analysis/stage07_temporal_trends/run_matched_pooled.py",
            "--output-dir", output / "trends", *opts)
    if args.target in ("probes", "all"):
        probe(output / "probes")


if __name__ == "__main__":
    main()
