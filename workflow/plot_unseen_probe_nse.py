"""NSE companion for the completed snow, rainfall-response and wetness probes.

No LSTM execution, fitting, prediction changes or new significance tests.
The existing G figure remains the eligibility/provenance reference.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, FuncFormatter
import numpy as np
import pandas as pd

from workflow.paired_attribution_core import atomic_csv, atomic_json, sha256
from workflow.plot_state_probe_results import configure, describe, jitter
from workflow.plot_unseen_mechanism_probe import COLORS, PANELS, ROLES, check_figure

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "outputs/state_probing"
SOURCE = STAGE / "received_full_20261019"
G_SOURCE = STAGE / "outputs_pooled_directions_20261019/source_data.csv"
OUTPUT = STAGE / "outputs_nse_three_targets_20261019"
METHODS = ("Baseline", "Trained", "Random", "Mismatch")
SEEDS = [f"B+random_{seed}" for seed in (20261016, 20261017, 20261018)]
READOUTS = ["B", "B+c", *SEEDS, "B+c_mismatched"]
UNITS = ["scenario", "basin_id", "role"]
GROUPS = ["panel", "target", "population", "event_class", "role"]


def nse_from_mse(mse, variance, n):
    mse, variance, n = np.broadcast_arrays(np.asarray(mse, float),
        np.asarray(variance, float), np.asarray(n, float))
    valid = np.isfinite(mse) & (mse >= 0) & np.isfinite(variance) & (variance > 1e-12) & (n >= 2)
    value = np.full(mse.shape, np.nan)
    value[valid] = 1 - mse[valid] / variance[valid]
    return value


def complete_random(values):
    return values.median(axis=1).where(values.notna().all(axis=1))


def build_source(physical, event, original):
    pieces = []
    for panel, target, population, event_class, _ in PANELS:
        old = original[original.panel.eq(panel)]
        g = old.pivot(index=UNITS, columns="method", values="value")
        eligible = g.notna().all(axis=1)
        assert g.notna().all(axis=1).equals(g.notna().any(axis=1))
        if target == "event_runoff_coefficient":
            part = event[event.variant.eq("lh7") & event.population.eq(population)]
        else:
            part = physical[physical.target.eq(target) & physical.population.eq(population)
                            & physical.event_class.eq(event_class)]
        part = part[part.readout.isin(READOUTS)]
        assert not part.duplicated(UNITS + ["readout"]).any()
        wide = {column: part.pivot(index=UNITS, columns="readout", values=column).reindex(g.index)
                for column in ("mse", "target_variance", "n", "R2")}
        for column in ("target_variance", "n"):
            for readout in READOUTS:
                np.testing.assert_allclose(wide[column].loc[eligible, readout],
                    wide[column].loc[eligible, "B"], rtol=1e-10, atol=1e-12, equal_nan=True)
        variance, dates = wide["target_variance"]["B"], wide["n"]["B"]
        raw = pd.DataFrame({"Baseline": wide["mse"]["B"], "Trained": wide["mse"]["B+c"],
            "Random": complete_random(wide["mse"][SEEDS]), "Mismatch": wide["mse"]["B+c_mismatched"]})
        original_g = g.copy()
        original_g["Baseline"] = pd.Series(0., index=g.index).where(eligible)
        for method in ("Trained", "Random", "Mismatch"):
            np.testing.assert_allclose(g.loc[eligible, method],
                1 - raw.loc[eligible, method] / raw.loc[eligible, "Baseline"], rtol=1e-8, atol=1e-10)
        stored = pd.DataFrame({"Baseline": wide["R2"]["B"], "Trained": wide["R2"]["B+c"],
            "Random": complete_random(wide["R2"][SEEDS]), "Mismatch": wide["R2"]["B+c_mismatched"]})
        common = eligible & raw.notna().all(axis=1) & dates.ge(2) & variance.gt(1e-12)
        status = np.select([~eligible, dates.lt(2), ~np.isfinite(variance) | variance.le(1e-12),
                            ~raw.notna().all(axis=1)],
            ["outside_original_eligibility", "fewer_than_two_test_dates", "zero_or_near_zero_target_variance",
             "incomplete_readout_errors"], default="ok")
        for method in METHODS:
            value = nse_from_mse(raw[method], variance, dates)
            np.testing.assert_allclose(value[eligible], stored.loc[eligible, method],
                                       rtol=1e-8, atol=1e-10, equal_nan=True)
            value = np.where(common, value, np.nan)
            frame = g.index.to_frame(index=False)
            frame["panel"], frame["target"], frame["population"] = panel, target, population
            frame["event_class"], frame["method"] = event_class, method
            frame["variant"] = "lh7" if target == "event_runoff_coefficient" else ""
            frame["value"], frame["nmse"] = value, 1 - value
            frame["mse"], frame["baseline_mse"] = raw[method].to_numpy(), raw.Baseline.to_numpy()
            frame["target_variance"], frame["n_test_dates_or_events"] = variance.to_numpy(), dates.to_numpy()
            frame["original_G"] = original_g[method].to_numpy()
            frame["original_G_eligible"], frame["normalization_status"] = eligible.to_numpy(), status
            pieces.append(frame)
    result = pd.concat(pieces, ignore_index=True)
    assert len(result) == 370 * 2 * 6 * 2 * 4
    assert not result.duplicated([*UNITS, "panel", "method"]).any()
    finite = result.value[np.isfinite(result.value)]
    assert len(finite) and finite.max() <= 1 + 1e-12
    return result


def draw_group(ax, part, position, color, method):
    valid = part[np.isfinite(part.value)]
    values = valid.value.to_numpy(float)
    if not len(values):
        return 0
    ids = valid.basin_id + "|" + valid.scenario
    marker = {"Baseline": "s", "Trained": "o", "Random": "o", "Mismatch": "x"}[method]
    style = {"facecolors": "none", "edgecolors": color} if method == "Random" else {"color": color}
    ax.scatter(position + jitter(ids) * .7, values, s=4.5, marker=marker, alpha=.24,
        linewidths=.35 if method in ("Random", "Mismatch") else 0, rasterized=True, zorder=2, **style)
    boxes = ax.boxplot([values], positions=[position], widths=.15, patch_artist=True,
        showfliers=False, whis=1.5, manage_ticks=False, zorder=3,
        medianprops={"color": "black", "linewidth": 1},
        boxprops={"edgecolor": color, "linewidth": .7},
        whiskerprops={"color": color, "linewidth": .65}, capprops={"color": color, "linewidth": .65})
    boxes["boxes"][0].set_facecolor(matplotlib.colors.to_rgba(color, .13))
    return len(values)


def make_figure(frame, signed_log=True, methods=METHODS):
    methods = tuple(methods)
    assert methods in (METHODS, ("Trained", "Random", "Mismatch"))
    configure()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 6.5), squeeze=False)
    fig.subplots_adjust(left=.12, right=.985, bottom=.14, top=.90, hspace=.62, wspace=.40)
    finite = frame.value[np.isfinite(frame.value)]
    low = min(float(finite.min()), 0.)
    if signed_log:
        for ax in axes.flat:
            ax.set_yscale("symlog", linthresh=.1, base=10)
        transform = axes[0, 0].yaxis.get_transform()
        edge = transform.transform(np.array([low, 1.]))
        low = float(transform.inverted().transform(edge[0] - (edge[1]-edge[0])*.06))
    else:
        low -= (1-low)*.06
    for ax, (panel, _, _, _, heading) in zip(axes.flat, PANELS):
        part = frame[frame.panel.eq(panel)]
        for index, role in enumerate(ROLES):
            center, counts = index*1.25, []
            offsets = (-.30, -.10, .10, .30) if "Baseline" in methods else (-.20, 0., .20)
            for offset, method in zip(offsets, methods):
                color = COLORS[role] if method == "Trained" else "#626C78" if method == "Baseline" else COLORS["control"]
                counts.append(draw_group(ax, part[part.role.eq(role) & part.method.eq(method)],
                                         center+offset, color, method))
            assert len(set(counts)) == 1
            ax.text(center, 1.025, f"n = {counts[0]} basin-directions", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7)
        ax.set_ylim(low, 1.15)
        if signed_log:
            power = int(np.ceil(np.log10(max(abs(low), 1))))
            ticks = [-10.**exponent for exponent in range(power, -1, -1)] + [-.1, 0., .1, 1.]
            ax.yaxis.set_major_locator(FixedLocator([tick for tick in ticks if low <= tick <= 1.15]))
        else:
            ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
        ax.axhline(0, color="#737E8A", linewidth=.65, linestyle=":", zorder=1)
        ax.set_xticks([0., 1.25], list(ROLES.values()))
        ax.set_xlim(-.54, 1.79)
        ax.set_ylabel("Probe NSE" + (" (symlog)" if signed_log else ""), fontsize=7)
        ax.text(-.01, 1.23, f"({panel})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
        ax.text(.10, 1.23, heading, transform=ax.transAxes, fontsize=7, va="bottom")
        ax.spines["left"].set_color("#737E8A")
        ax.spines["bottom"].set_color("#737E8A")
        ax.tick_params(width=.7, length=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E7ED", linewidth=.5)
    handles = [Line2D([], [], marker="s", color="none", markerfacecolor="#626C78", markeredgecolor="#626C78", markersize=4),
        Line2D([], [], marker="o", color="none", markerfacecolor="black", markeredgecolor="black", markersize=4),
        Line2D([], [], marker="o", color="none", markerfacecolor="none", markeredgecolor=COLORS["control"], markersize=4),
        Line2D([], [], marker="x", color=COLORS["control"], linestyle="none", markersize=4)]
    labels = ["Meteorological baseline B", "Trained state", "Random states (3-seed median)", "Cross-year mismatch"]
    selected = [METHODS.index(method) for method in methods]
    fig.legend([handles[i] for i in selected], [labels[i] for i in selected],
        loc="lower center", ncol=2 if "Baseline" in methods else 3,
        bbox_to_anchor=(.54, .025), fontsize=7, columnspacing=1.5)
    return fig


def main():
    protected_dirs = [SOURCE, G_SOURCE.parent, STAGE / "outputs_pooled_swe_soil_20261019"]
    tracked = [p for directory in protected_dirs for p in directory.rglob("*") if p.is_file()]
    before = {str(path): sha256(path) for path in tracked}
    kwargs = dict(dtype={"basin_id": str}, float_precision="round_trip")
    physical, event = pd.read_csv(SOURCE / "physical_metrics.csv", **kwargs), pd.read_csv(SOURCE / "event_metrics.csv", **kwargs)
    original = pd.read_csv(G_SOURCE, **kwargs)
    assert physical.regional_scope.eq("regional-unseen").all() and event.regional_scope.eq("regional-unseen").all()
    frame = build_source(physical, event, original)
    OUTPUT.mkdir(exist_ok=True)
    atomic_csv(OUTPUT / "source_data.csv", frame)
    atomic_csv(OUTPUT / "summary.csv", describe(frame, GROUPS+["method"]))
    atomic_csv(OUTPUT / "coverage.csv", frame.groupby(GROUPS+["method", "normalization_status"], dropna=False)
               .size().rename("n_basin_directions").reset_index())
    wide = frame.pivot(index=GROUPS+["basin_id", "scenario"], columns="method", values="value")
    contrasts = pd.concat([(wide.Trained-wide[method]).rename("value").reset_index().assign(
        comparison="Trained minus "+method.lower()) for method in ("Baseline", "Random", "Mismatch")], ignore_index=True)
    atomic_csv(OUTPUT / "paired_differences.csv", contrasts)
    atomic_csv(OUTPUT / "paired_summary.csv", describe(contrasts, GROUPS+["comparison"]))
    quality = dict(no_refitting=True, no_prediction_changes=True, no_new_p_values=True,
        metric="NSE = 1 - MSE / variance of reference on the same Test subset",
        requested_rows=len(frame), finite_rows=int(np.isfinite(frame.value).sum()),
        new_variance_or_sample_size_undefined_rows=int((frame.original_G_eligible & frame.value.isna()).sum()),
        shared_y_limits=True, all_finite_tails_retained=True, figures={})
    for signed_log in (True, False):
        stem = "unseen_probe_nse_three_targets_3x2_" + ("symlog" if signed_log else "linear_full")
        fig = make_figure(frame, signed_log)
        quality["figures"][stem] = check_figure(fig, frame)
        for suffix in (".png", ".pdf", ".svg"):
            fig.savefig(OUTPUT / (stem+suffix), dpi=600, facecolor="white")
        fig.savefig(OUTPUT / (stem+"_preview.png"), dpi=300, facecolor="white")
        plt.close(fig)
        print("Saved:", stem, flush=True)
    assert before == {str(path): sha256(path) for path in tracked}
    quality.update(original_G_data_and_figures_unchanged=True, input_hashes=before,
                   script_sha256=sha256(Path(__file__)))
    atomic_json(OUTPUT / "qa.json", quality)
    print(OUTPUT)


if __name__ == "__main__":
    main()
