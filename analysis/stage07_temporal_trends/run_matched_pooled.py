"""Apply the 10--30 event gates to BOTH maps and pooled figure-4 histories."""
from pathlib import Path
import argparse
import json
import platform

import fitz
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import scipy
from scipy.stats import false_discovery_control
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REFERENCE = HERE / "reference"
SOURCE_TRENDS = ROOT / "data/source_data/trends"

import trend_reference as reference

frequency, intensity = reference.frequency, reference.intensity
CLASSES = (1, 2, 3)
THRESHOLDS = reference.THRESHOLDS


def retained_membership(mapped, threshold, metric):
    """Select on count/technical eligibility, never on trend direction or p."""
    count = "class_events_1982_2010" if metric == "frequency" else "n_events_1982_2010"
    constant = "constant_count" if metric == "frequency" else "constant_intensity"
    keep = (mapped[count] >= threshold) & mapped.status.isin(["estimated", constant])
    selected = mapped.loc[keep, ["basin_id", "class_id", count, "status"]].copy()
    if set(selected.class_id) != set(CLASSES):
        raise ValueError("Every class must retain at least one technically eligible basin")
    if selected.duplicated(["basin_id", "class_id"]).any():
        raise ValueError("Duplicate selected basin-class pair")
    return selected


def filter_events(events, membership):
    """Keep only class-specific basin members, fixed over the WHOLE series."""
    selected_keys = pd.MultiIndex.from_frame(membership[["basin_id", "class_id"]])
    event_keys = pd.MultiIndex.from_arrays([events.basin_id, events.new_class])
    selected = events.loc[event_keys.isin(selected_keys)].copy()
    if selected.empty or selected.event_id.duplicated().any():
        raise ValueError("Empty or duplicated selected event catalogue")
    return selected


def pooled_sources(events, membership, original_start):
    """Event-weighted annual peaks and trailing 360-calendar-day statistics.

    The catalogue-wide warm-up boundary stays fixed across thresholds; the first
    event of a filtered class is not a new observation-coverage boundary.
    """
    counts = membership.groupby("class_id").basin_id.nunique().to_dict()
    _, annual_i = intensity.annual_tables(events)
    annual_i["n_selected_basins"] = annual_i.class_id.map(counts)
    annual_f = annual_i[["water_year", "class_id", "n_events", "annual_point_date",
                         "n_selected_basins"]].copy()
    overall_f, annual_f = frequency.annual_trends(annual_f)
    grid = pd.MultiIndex.from_product(
        [pd.date_range("1980-10-01", "2010-09-30"), CLASSES], names=["date", "class_id"])
    grouped = events.groupby(["peak_date", "new_class"]).agg(
        n_events=("event_id", "size"), peak_sum_mm_day=("observed_peak_mm_day", "sum"))
    grouped.index = grouped.index.set_names(grid.names)
    daily = grouped.reindex(grid, fill_value=0).reset_index()
    daily.loc[daily.date < original_start, ["n_events", "peak_sum_mm_day"]] = np.nan
    parts = []
    for c, part in daily.groupby("class_id", sort=True):
        part = part.copy()
        part["n_selected_basins"] = counts[c]
        part["n_events_360d_total"] = part.n_events.rolling(360, min_periods=360).sum()
        part["peak_sum_360d_mm_day"] = part.peak_sum_mm_day.rolling(360, min_periods=360).sum()
        part["mean_peak_360d_mm_day"] = part.peak_sum_360d_mm_day / part.n_events_360d_total.replace(0, np.nan)
        parts.append(part)
    return annual_f, annual_i, pd.concat(parts, ignore_index=True), overall_f


def verify_pooled(events, membership, annual_f, annual_i, daily):
    """Independent event totals/means and literal-date rolling-window checks."""
    direct = events.groupby(["water_year", "new_class"]).observed_peak_mm_day.agg(["size", "mean"])
    keys = pd.MultiIndex.from_frame(annual_f[["water_year", "class_id"]])
    np.testing.assert_array_equal(annual_f.n_events, direct["size"].reindex(keys, fill_value=0))
    np.testing.assert_allclose(annual_i.mean_peak_mm_day, direct["mean"].reindex(keys), equal_nan=True)
    np.testing.assert_array_equal(
        annual_f.groupby("class_id").n_events.sum().to_numpy(),
        events.groupby("new_class").size().to_numpy())
    expected_counts = membership.groupby("class_id").basin_id.nunique()
    for c in CLASSES:
        if not annual_f.loc[annual_f.class_id == c, "n_selected_basins"].eq(expected_counts[c]).all():
            raise ValueError("The selected basin set must remain fixed across years")
        for end in pd.to_datetime(["1982-09-30", "1996-09-30", "2010-09-30"]):
            sample = events.loc[(events.new_class == c) & events.peak_date.between(end - pd.Timedelta(days=359), end)]
            row = daily.loc[(daily.class_id == c) & (daily.date == end)].iloc[0]
            np.testing.assert_allclose(row.n_events_360d_total, len(sample))
            np.testing.assert_allclose(row.mean_peak_360d_mm_day, sample.observed_peak_mm_day.mean(), equal_nan=True)


def summary_rows(metric, threshold, events, membership, overall, baseline):
    slope = reference.METRICS[metric][0]
    finite = np.isfinite(overall.p_hac_lag1)
    np.testing.assert_allclose(overall.loc[finite, "q_bh_three_classes"],
                              false_discovery_control(overall.loc[finite, "p_hac_lag1"].to_numpy()))
    rows = []
    for c in CLASSES:
        current = overall.loc[overall.class_id == c].iloc[0]
        original = baseline.loc[baseline.class_id == c].iloc[0]
        selected = events.loc[events.new_class == c]
        rows.append({"metric": metric, "threshold": threshold, "class_id": c,
                     "class_name": intensity.CLASS_NAMES[c],
                     "n_selected_basins": int((membership.class_id == c).sum()),
                     "n_events_WY1981_2010": len(selected),
                     "n_events_WY1982_2010": int((selected.water_year >= 1982).sum()),
                     "n_annual_observations": int(current.n_annual_observations),
                     "slope_per_decade": current[slope], "p_hac_lag1": current.p_hac_lag1,
                     "q_bh_three_classes": current.q_bh_three_classes,
                     "all370_slope_per_decade": original[slope], "all370_p_hac_lag1": original.p_hac_lag1,
                     "slope_change_vs_all370": current[slope] - original[slope]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/trends")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    protected_files = [*REFERENCE.glob("*.csv"), *SOURCE_TRENDS.glob("min_*/*_basin_trends.csv")]
    protected = {str(p): reference.sha(p) for p in protected_files if p.is_file()}
    catalog = ROOT / "data/flood_events.csv"
    coordinate_table = HERE / "inputs/basin_coordinates.csv"
    inputs = (catalog, coordinate_table)
    input_hashes = {str(path): reference.sha(path) for path in inputs}
    events = intensity.load_assignments(catalog)
    events, _ = intensity.attach_peaks(events, intensity.load_peak_table(catalog), False)
    coordinates = pd.read_csv(coordinate_table, dtype={"basin_id": str})
    coordinates["basin_id"] = intensity.normalize_ids(coordinates.basin_id)
    annual_f = frequency.share_annual_table(events)
    annual_i, full_pooled_i = intensity.annual_tables(events)
    original_start = events.peak_date.min()
    base_f = pd.read_csv(REFERENCE / "baseline_frequency_20_40_20.csv", dtype={"basin_id": str})
    base_i = pd.read_csv(REFERENCE / "baseline_mean_intensity_20_40_20.csv", dtype={"basin_id": str})
    limits_f = frequency.class_color_limits(base_f, reference.METRICS["frequency"][0])
    limits_i = {c: float(np.percentile(np.abs(base_i.loc[(base_i.class_id == c) & (base_i.status == "estimated"),
                                                                      reference.METRICS["mean_intensity"][0]]), 95)) for c in CLASSES}
    baselines = {metric: pd.read_csv(REFERENCE / f"pooled_{metric}_unchanged.csv") for metric in reference.METRICS}
    runs, rows, checks, prior_sets = {}, [], [], {}
    for threshold in tqdm(THRESHOLDS, desc="Recompute matched basin populations", unit="gate"):
        folder = output / f"min_{threshold:02d}"
        folder.mkdir(exist_ok=True)
        mapped_f = frequency.basin_trends(annual_f, class_min_events=(threshold,) * 3, metric="count")
        mapped_i, _ = intensity.compute_trends(annual_i, full_pooled_i.copy(), {c: threshold for c in CLASSES})
        memberships = {}
        for metric, mapped in (("frequency", mapped_f), ("mean_intensity", mapped_i)):
            source_file = SOURCE_TRENDS / f"min_{threshold:02d}" / f"{metric}_basin_trends.csv"
            previous = pd.read_csv(source_file, dtype={"basin_id": str})
            pd.testing.assert_frame_equal(mapped, previous, check_dtype=False, rtol=1e-11, atol=1e-13)
            membership = retained_membership(mapped, threshold, metric)
            selected = filter_events(events, membership)
            pooled_f, pooled_i, daily, overall_f = pooled_sources(selected, membership, original_start)
            if metric == "frequency":
                pooled, overall = pooled_f, overall_f
            else:
                mapped_again, overall = intensity.compute_trends(annual_i, pooled_i, {c: threshold for c in CLASSES})
                pd.testing.assert_frame_equal(mapped, mapped_again)
                pooled = pooled_i
            verify_pooled(selected, membership, pooled_f, pooled_i, daily)
            slope = reference.METRICS[metric][0]
            response = "n_events" if metric == "frequency" else "mean_peak_mm_day"
            for c in CLASSES:
                part = pooled.loc[(pooled.class_id == c) & pooled.used_for_regression].sort_values("water_year")
                independent = frequency.fit_calendar_hac(part.water_year.to_numpy(), part[response].to_numpy())
                row = overall.loc[overall.class_id == c].iloc[0]
                np.testing.assert_allclose([row[slope], row.p_hac_lag1],
                                          [independent["slope_pp_per_decade"], independent["p"]], rtol=1e-10, atol=1e-12)
            keys = set(map(tuple, membership[["basin_id", "class_id"]].to_numpy()))
            if metric in prior_sets and not keys <= prior_sets[metric]:
                raise ValueError("Basin sets must be nested as thresholds increase")
            prior_sets[metric] = keys
            memberships[metric] = keys
            for name, frame in (("basin_trends", mapped), ("selected_basins", membership),
                                ("pooled_annual", pooled), ("pooled_rolling_360d", daily), ("pooled_trends", overall)):
                frame.to_csv(folder / f"{metric}_{name}.csv", index=False, encoding="utf-8-sig")
            selected[["event_id", "basin_id", "new_class", "peak_date", "water_year", "observed_peak_mm_day"]].to_csv(
                folder / f"{metric}_selected_events.csv", index=False, encoding="utf-8-sig")
            rows.extend(summary_rows(metric, threshold, selected, membership, overall, baselines[metric]))
            runs[(threshold, metric)] = (mapped, pooled, daily, overall, membership)
            checks.append({"threshold": threshold, "metric": metric, "left_map_identical_to_previous": True,
                           "event_totals_annual_means_and_9_rolling_windows_checked": True,
                           "annual_OLS_and_HAC_checked_independently": True})
        checks.append({"threshold": threshold, "same_class_basin_sets_for_both_metrics":
                       memberships["frequency"] == memberships["mean_intensity"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "pooled_threshold_summary.csv", index=False, encoding="utf-8-sig")
    print(summary[["metric", "threshold", "class_id", "n_selected_basins", "n_events_WY1981_2010",
                   "slope_per_decade", "p_hac_lag1"]].to_string(index=False), flush=True)
    text_qa, pages = [], []
    if not args.statistics_only:
        native_book = output / "figure4_matched_pooled_threshold_comparison_native.pdf"
        with PdfPages(native_book) as pdf:
            progress = tqdm(total=10, desc="Render matched left/right figures", unit="figure")
            for threshold in THRESHOLDS:
                folder = output / f"min_{threshold:02d}"
                for metric, figure in (("frequency", "4_1"), ("mean_intensity", "4_2")):
                    mapped, pooled, daily, overall, membership = runs[(threshold, metric)]
                    counts = membership.groupby("class_id").basin_id.nunique().to_dict()
                    pdf.attach_note(f"Figure {figure}; minimum {threshold} events/basin/class in WY1982-2010; "
                                    f"BOTH map and right series use the class-specific gate; basin counts {counts}")
                    if metric == "frequency":
                        frequency.plot_figure(mapped.merge(coordinates, on="basin_id", validate="many_to_one"),
                                              daily, pooled, overall, frequency.load_states(frequency.DEFAULT_STATES),
                                              folder, .05, metric="count", white_neutral=True, marker_size=11,
                                              color_limit=limits_f, pdf_pages=pdf, pooled_basin_counts=counts)
                    else:
                        colors = intensity.draw_figure(mapped, pooled, daily, overall, coordinates,
                                                       intensity.STAGE.parents[1] / "data/map/gz_2010_us_040_00_500k.shp",
                                                       folder, "", color_limits=limits_i, pdf_pages=pdf,
                                                       pooled_basin_counts=counts)
                        colors.to_csv(folder / "intensity_color_display.csv", index=False)
                    pages.append((threshold, figure, metric))
                    progress.update()
            progress.close()
        final_book = output / "figure4_matched_pooled_threshold_comparison.pdf"
        with fitz.open(native_book) as doc:
            doc.set_toc([[1, f"Minimum {t} events | Figure {figure} | Matched class-specific basins", i + 1]
                         for i, (t, figure, _) in enumerate(pages)])
            doc.set_page_labels([{"startpage": i, "prefix": f"min{t}_fig{figure}_", "style": "D", "firstpagenum": 1}
                                 for i, (t, figure, _) in enumerate(pages)])
            for i, page in enumerate(doc):
                sizes = sorted({round(span["size"], 3) for block in page.get_text("dict")["blocks"]
                                for line in block.get("lines", []) for span in line["spans"]})
                if not set(sizes) <= {7., 9.}:
                    raise ValueError(f"Unexpected font sizes: {sizes}")
                page.get_pixmap(dpi=300, alpha=False).save(output / f"page_{i + 1:02d}_qa_preview.png")
                text_qa.append({"page": i + 1, "threshold": pages[i][0], "figure": pages[i][1], "font_sizes_pt": sizes})
            doc.save(final_book, garbage=4, deflate=True)
    assert protected == {path: reference.sha(path) for path in protected}
    assert input_hashes == {path: reference.sha(path) for path in input_hashes}
    qa = {"figure_contract": "Test whether class-specific pooled histories/trends change when the map eligibility gate also defines their population",
          "archetype": "quantitative grid; existing map/time-series layout reused structurally",
          "backend": "python", "thresholds": THRESHOLDS,
          "input_population": {"events": len(events), "basins": events.basin_id.nunique()},
          "membership": "Per class, count >= gate in WY1982-2010 plus original >=3 usable years; retain eligible constants; no filtering on p/direction",
          "time_population": "Class-specific basin membership fixed for all WY1981-2010; annual and rolling statistics use ALL class events in those basins",
          "frequency": "Total events, NOT normalized per basin; WY1981 visible but excluded from OLS/HAC lag1 fits",
          "mean_intensity": "Event-weighted observed peak mean, NOT equal weighting of basin annual means; missing no-event means remain NA",
          "rolling": "Trailing 360 calendar days, inclusive current day; preserve catalogue-wide warm-up boundary",
          "warm_up_first_catalogue_event": original_start.isoformat(),
          "color_limits_fixed_from_original_20_40_20": {"frequency": limits_f, "mean_intensity": limits_i},
          "multiplicity": "Map BH per metric/gate across finite basin-class p; pooled BH per metric/gate across three classes; annotations show raw p",
          "reviewer_risks": ["Different gates/classes select different basin populations; raw total count slopes are not directly comparable per-basin rates",
                             "Five nested exploratory sensitivity fits are not independent replications and must not be selected by significance",
                             "Models and Q95 thresholds differ across reciprocal periods; daily Q coverage is not audited; this is descriptive catalogue analysis, not climate attribution"],
          "checks": checks, "pdf_pages": text_qa, "input_sha256": input_hashes,
          "protected_sha256": protected, "reference_tables_unchanged": True,
          "statistics_only": args.statistics_only,
          "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                       "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}}
    (output / "matched_pooled_qa.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Outputs: {output}; reference tables verified.")


if __name__ == "__main__":
    main()
