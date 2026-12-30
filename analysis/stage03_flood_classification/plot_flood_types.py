"""Figure 1. Trace the four DTW clusters to the three final flood types."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path
import pandas as pd


def figure1(catalog, output):
    events = pd.read_csv(catalog, usecols=["event_id", "cluster", "new_class"])
    counts = pd.crosstab(events.cluster, events.new_class).reindex(
        index=[2, 1, 3, 4], columns=[1, 2, 3], fill_value=0)
    n = len(events)
    if not events.event_id.is_unique or counts.to_numpy().sum() != n or n == 0:
        raise ValueError("Each event must have one cluster and one final flood type")
    output.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output / "cluster_to_type.csv")

    purple, blue, green, gray = "#794A9D", "#216AAE", "#1A7E76", "#A1A1A1"
    origins = {2: ("Mixed response", gray), 1: ("Recent precipitation", blue),
               3: ("Recent precipitation", blue), 4: ("Lagged response", green)}
    targets = {1: ("Snowmelt-dominated floods", purple),
               2: ("Recent precipitation-dominated floods", blue),
               3: ("Excess soil moisture-dominated floods", green)}
    fig, ax = plt.subplots(figsize=(8, 3.1))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 444), ylim=(171, 0))
    ax.axis("off")
    unit = (152 - 3 * 2.65) / n
    width = 25.5
    left, right = 108, 284

    def nodes(totals, x, labels, title, is_source):
        # Equal ribbon thickness per event on both sides, including the mixed cluster.
        gap = (152 - n * unit) / (len(totals) - 1)
        y = 15.8
        positions = {}
        ax.text(x + width / 2, 7, title, ha="center", va="center", weight="bold", fontsize=9)
        for key, total in totals.items():
            label, color = labels[key]
            positions[key] = y
            height = total * unit
            ax.add_patch(Rectangle((x, y), width, height, color=color, lw=0))
            ax.text(x + width / 2, y + height / 2, f"{total / n:.1%}", fontsize=9,
                    ha="center", va="center", color="black" if color == gray else "white")
            ax.text(x - 4 if is_source else x + width + 4, y + height / 2,
                    f"{label} (cluster {key})" if is_source else label, fontsize=9,
                    va="center", ha="right" if is_source else "left")
            y += height + gap
        return positions

    start = nodes(counts.sum(axis=1), left, origins, "DTW clusters", True)
    end = nodes(counts.sum(axis=0), right, targets, "Final flood types", False)
    x = left + width
    bend = (right - x) * .515
    for source, row in counts.iterrows():
        for target, count in row.items():
            if not count:
                continue
            a, b, h = start[source], end[target], count * unit
            points = [(x, a), (x + bend, a), (right - bend, b), (right, b),
                      (right, b + h), (right - bend, b + h), (x + bend, a + h), (x, a + h)]
            path = Path(points, [Path.MOVETO] + [Path.CURVE4] * 3 + [Path.LINETO] + [Path.CURVE4] * 3)
            ax.add_patch(PathPatch(path, color=targets[target][1], alpha=.43, lw=.6))
            start[source] += h
            end[target] += h
    fig.savefig(output / "figure_1.pdf", bbox_inches="tight")
    plt.close(fig)
