"""Compare frozen flood groups with Zhang et al. (2022), author EventClass.m."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = (HERE / "../..").resolve()
START, END = "1981-10-01", "2010-09-30"
KEYS = ["event_id", "basin_id", "peak_date"]
TYPES = ["短时强降雨参考", "过剩土壤水参考", "融雪参考", "雨雪复合参考"]
STATUSES = ["数据不足"]
RAW = {1: "原融雪主导洪水", 2: "原近期降水主导洪水",
       3: "原过剩土壤水主导洪水"}
FINAL = {1: RAW[1][1:], 2: RAW[2][1:], 3: RAW[3][1:]}
SOIL = [f"volumetric_soil_water_layer_{i}_mean" for i in (1, 2, 3)]
P, T = "total_precipitation_sum", "temperature_2m_mean"


def index_files(directory, glob, wanted, allow_subset=False):
    files = {}
    for path in directory.rglob(glob):
        basin = path.stem.removeprefix("camels_").split("_")[0]
        if basin not in wanted:
            continue
        if basin in files:
            raise ValueError(f"Duplicate files for {basin} in {directory}")
        files[basin] = path
    if not files or (not allow_subset and wanted - files.keys()):
        raise ValueError(f"Missing {len(wanted - files.keys())} basin files in {directory}")
    return files


def calendar(frame):
    if frame.empty or frame.index.has_duplicates or frame.index.hasnans:
        raise ValueError("Empty, missing, or duplicate daily dates")
    return frame.sort_index().asfreq("D")


def load_streamflow(path, area):
    flow = pd.read_csv(path, sep=r"\s+", header=None, usecols=[1, 2, 3, 4],
                       names=["year", "month", "day", "cfs"])
    flow.index = pd.to_datetime(flow[["year", "month", "day"]])
    return calendar(flow.cfs.where(flow.cfs.ge(0)) * 2.4465755455488 / area)


def load_weather(path, is_caravan):
    if is_caravan:
        weather = pd.read_csv(path, usecols=["date", P, T, *SOIL], parse_dates=["date"]).set_index("date")
        soil = weather[SOIL].where(weather[SOIL].ge(0) & weather[SOIL].le(1))
        weather["soil"] = soil @ np.array([.07, .21, .72])
        weather = weather[[P, T, "soil"]].rename(columns={P: "precip", T: "temp"})
    else:
        weather = pd.read_csv(path, sep=r"\s+", skiprows=3,
                              usecols=["Year", "Mnth", "Day", "prcp(mm/day)", "tmax(C)", "tmin(C)"])
        weather.index = pd.to_datetime(weather[["Year", "Mnth", "Day"]].set_axis(["year", "month", "day"], axis=1))
        weather["precip"] = weather["prcp(mm/day)"]
        weather["temp"] = (weather["tmax(C)"] + weather["tmin(C)"]) / 2
        weather = weather[["precip", "temp"]]
    if not weather.temp.dropna().between(-90, 70).all() or weather.precip.quantile(.99) > 300:
        raise ValueError(f"Expected temperature in Celsius and precipitation in mm/day: {path}")
    return calendar(weather)


def rain_and_melt(precip, temperature):
    """Partition at the reported 274.5 K and cap melt at available snow."""
    rain = np.full(len(precip), np.nan)
    melt = rain.copy()
    store = 0.0
    for i, (p, temp) in enumerate(zip(precip, temperature)):
        if not (np.isfinite(p) and p >= 0 and np.isfinite(temp)):
            continue
        if temp < 1.35:
            store += p
            rain[i], melt[i] = 0.0, 0.0
        else:
            amount = min(store, 2.0 * (temp - 1.35))
            store -= amount
            rain[i], melt[i] = p, amount
    return rain, melt


def response_days(forcing, flow):
    """Daily adaptation of Giani et al.'s detrending moving-average correlation."""
    series = pd.concat([forcing, flow], axis=1).loc[START:END]
    valid = series.notna().all(axis=1)
    integrated = series.fillna(0).cumsum()
    correlations = []
    for lag in range(1, 16):
        width = 2 * lag + 1
        covered = valid.rolling(width, center=True).sum().eq(width)
        departures = (integrated - integrated.rolling(width, center=True).mean()).loc[covered]
        correlations.append(departures.corr().iloc[0, 1])
    return int(np.nanargmin(correlations)) + 1 if np.isfinite(correlations).any() else None


def event_features(peak, daily, lag, valleys, soil, soil_mean, rain_mean):
    if lag is None:
        start = peak - pd.Timedelta(days=7)
        antecedent_days = 8
    else:
        previous = valleys[(valleys < peak) & (valleys >= peak - pd.Timedelta(days=90))]
        if not len(previous):
            return {}
        start = previous[-1] - pd.Timedelta(days=lag)
        antecedent_days = 10
    during = daily.reindex(pd.date_range(start, peak))
    before = daily.reindex(pd.date_range(end=start - pd.Timedelta(days=1), periods=antecedent_days))
    if during[["rain", "melt"]].isna().any().any() or before[["rain", "flow"]].isna().any().any():
        return {}
    if "soil" in before:
        soil = before.soil.mean(skipna=False)
    return dict(window_start=start, response_lag_days=lag, forcing_days=len(during),
                antecedent_days=antecedent_days,
                rain_avg=during.rain.mean(), rain_max3=during.rain.rolling(3).mean().max(),
                melt_avg=during["melt"].mean(), melt_max3=during["melt"].rolling(3).mean().max(),
                antecedent_effective_rain=(before.rain - before.flow).mean(), antecedent_soil=soil,
                longterm_soil_mean=soil_mean, longterm_rain_mean=rain_mean)


def classify(features):
    """Follow author EventClass.m with the fixed published threshold vector."""
    v = features
    if not v or not np.isfinite([v[k] for k in (
            "rain_avg", "rain_max3", "melt_avg", "melt_max3", "antecedent_effective_rain",
            "antecedent_soil", "longterm_soil_mean", "longterm_rain_mean")]).all() or min(
                v["longterm_rain_mean"], v["longterm_soil_mean"]) <= 0:
        return "数据不足", "", ""
    p, p3, p0 = v["rain_avg"], v["rain_max3"], v["longterm_rain_mean"]
    # The benchmark uses distinct rainfall thresholds in the snowmelt branch.
    if v["melt_avg"] >= 0.28 * p0:
        melt = v["melt_avg"] > 1.45 * p or v["melt_max3"] > 5.14 * p
        rain = p > 2.32 * p0 or p3 > 6.26 * p0
        return TYPES[2] if melt and not rain else TYPES[3], melt, rain

    rain = p > 2.96 * p0 or p3 > 4.71 * p0
    pa = v["antecedent_effective_rain"]
    antecedent = pa > 1.39 * p0 and (
        pa > 1.33 * p or v["antecedent_soil"] > 1.28 * v["longterm_soil_mean"])
    return TYPES[0] if rain and not antecedent else TYPES[1], rain, antecedent


def cached_soil(group):
    # Recover the complete 8 days ending t-8 from the two nested means ending t-1.
    prefix = "antecedent_root_zone"
    good = group[f"{prefix}_coverage_7d"].eq(1) & group[f"{prefix}_coverage_15d"].eq(1)
    soil = ((15 * group[f"{prefix}_soil_water_15d"] - 7 * group[f"{prefix}_soil_water_7d"]) / 8)
    soil = soil.where(good & soil.between(0, 1))
    # Approximate each monthly background by integrating the archived rank–value pairs.
    df = group[[f"{prefix}_percentile_15d", f"{prefix}_soil_water_15d"]].copy()
    df.columns = ["rank", "state"]
    df = df.loc[group[f"{prefix}_coverage_15d"].eq(1)].dropna().sort_values("rank")
    monthly_means = []
    for _, month in df.groupby(group.peak_date.dt.month):
        q = month.groupby("rank").state.mean()
        if len(q) >= 4:
            grid = np.linspace(.005, .995, 100)
            monthly_means.append(np.interp(grid, q.index, q.values).mean())
    return soil, np.mean(monthly_means) if len(monthly_means) >= 8 else np.nan


def load_catalog(args):
    frozen = args.inputs / "frozen_raw_assignments.csv"
    peaks = args.inputs / "observed_peak_events_46440.csv"
    if not frozen.exists():
        frozen = ROOT / "analysis/stage05_physical_benchmark/inputs/frozen_raw_assignments.csv"
    if not peaks.exists():
        peaks = ROOT / "analysis/stage05_physical_benchmark/inputs/observed_peak_events_46440.csv"
    event = pd.read_csv(frozen, dtype={"basin_id": str}, parse_dates=["peak_date"])
    obs = pd.read_csv(peaks, dtype={"basin_id": str}, parse_dates=["peak_date"],
                      usecols=KEYS + ["observed_peak_mm_day", "area_gages2_km2", "new_class"])
    data = event.merge(obs, on=KEYS, validate="one_to_one")
    if len(data) != len(event) or len(data) != len(obs) or data.duplicated(["basin_id", "peak_date"]).any():
        raise ValueError("Event catalogs disagree")
    if args.daymet_dir:
        with ZipFile(args.metrics_archive) as z:
            with z.open("outputs_caravan/all_event_physical_metrics.csv") as stream:
                cols = lambda c: c in KEYS or c.startswith("antecedent_root_zone_")
                metrics = pd.read_csv(stream, dtype={"basin_id": str}, parse_dates=["peak_date"], usecols=cols)
        data = data.merge(metrics, on=KEYS, validate="one_to_one")
        if len(data) != len(event):
            raise ValueError("Cached metrics do not match the event catalog")
    return data


def comparison_table(events, class_column):
    """Table S2 counts, with the event-based method as the row denominator."""
    references = [TYPES[2], TYPES[0], TYPES[1]]
    matched = events.loc[events.reference.isin(references)]
    counts = pd.crosstab(matched.reference, matched[class_column]).reindex(
        index=references, columns=[1, 2, 3], fill_value=0)
    if counts.to_numpy().sum() != len(matched):
        raise ValueError("Missing or unknown flood type on a comparable event")
    counts.index = pd.Index(["Snowmelt", "Short-duration intense rainfall",
                             "Excess soil moisture"], name="Event-based type")
    counts.columns = ["Snowmelt", "Recent precipitation", "Excess soil moisture"]
    return counts


def save_results(events, output):
    for panel, column in (("a", "original_class"), ("b", "new_class")):
        comparison_table(events, column).to_csv(output / f"table_S2{panel}.csv")
    all_types = TYPES + STATUSES
    events["raw_name"] = events.original_class.map(RAW)
    events["current_name"] = events.new_class.map(FINAL)
    if events[["raw_name", "current_name"]].isna().any().any():
        raise ValueError("Unexpected flood class in the comparison")
    summaries = []
    for scope, subset in (("all_events", events), ("matched_annual_maxima", events.loc[events.annual_maximum])):
        for group in ("raw_name", "current_name"):
            table = pd.crosstab(subset[group], subset.reference).reindex(columns=all_types, fill_value=0)
            rows = list(RAW.values()) if group == "raw_name" else list(FINAL.values())
            table = table.reindex(rows, fill_value=0)
            table.to_csv(output / f"{scope}_{group}_counts.csv", encoding="utf-8-sig")
            (100 * table.div(table.sum(axis=0).replace(0, np.nan))).to_csv(
                output / f"{scope}_{group}_pct_within_reference.csv", encoding="utf-8-sig")
            matched = sum(table.loc[rows[i], ref] for i, ref in enumerate((TYPES[2], TYPES[0], TYPES[1])))
            n_reference = int(table[TYPES[:3]].to_numpy().sum())
            summaries.append(dict(scope=scope, labels=group, events=len(subset),
                                  resolved=int(table[TYPES].to_numpy().sum()),
                                  n_comparable_reference=n_reference, n_match=matched,
                                  matching_percent=100 * matched / n_reference if n_reference else np.nan))
    pd.DataFrame(summaries).to_csv(output / "agreement.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    weather = parser.add_mutually_exclusive_group(required=True)
    weather.add_argument("--daymet-dir", type=Path, help="Fixed-window trial with cached Caravan soil water")
    weather.add_argument("--caravan-dir", type=Path, help="Daily Caravan, variable event windows")
    parser.add_argument("--streamflow-dir", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=HERE / "inputs")
    parser.add_argument("--metrics-archive", type=Path, default=ROOT / "flood_benchmark_return_all.zip")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-basins", type=int)
    parser.add_argument("--available-daymet", action="store_true",
                        help="For the local trial, use the subset with available Daymet files")
    args = parser.parse_args()
    data = load_catalog(args)
    basins = sorted(data.basin_id.unique())[:args.limit_basins]
    files = index_files(args.caravan_dir or args.daymet_dir,
                        "*.csv" if args.caravan_dir else "*_lump_cida_forcing_leap.txt", set(basins),
                        allow_subset=args.daymet_dir is not None and args.available_daymet)
    basins = sorted(files)
    flow_files = index_files(args.streamflow_dir, "*_streamflow_qc.txt", set(basins))
    records = []
    for i, (basin, part) in enumerate(data.loc[data.basin_id.isin(basins)].groupby("basin_id"), 1):
        area = part.area_gages2_km2.unique()
        if len(area) != 1 or area[0] <= 0:
            raise ValueError(f"Invalid drainage area for {basin}")
        flow = load_streamflow(flow_files[basin], area[0])
        peaks = flow.reindex(part.peak_date)
        if not np.allclose(peaks, part.observed_peak_mm_day):
            raise ValueError(f"Observed streamflow disagrees with event catalog for {basin}")
        complete_years = flow.loc["1982":"2009"].resample("YS").count()
        year_length = 365 + complete_years.index.is_leap_year
        valid_years = complete_years.index.year[complete_years.eq(year_length)]
        amf = set(flow.loc[flow.index.year.isin(valid_years)].groupby(lambda t: t.year).idxmax())
        daily = load_weather(files[basin], bool(args.caravan_dir))
        daily["rain"], daily["melt"] = rain_and_melt(daily.precip.to_numpy(), daily.temp.to_numpy())
        daily["flow"] = flow
        rain_mean = daily.rain.loc[START:END].mean()
        lag = None
        valleys = None
        soil = pd.Series(np.nan, index=part.index)
        if args.caravan_dir:
            soil_mean = daily.soil.loc[START:END].mean()
            lag = response_days(daily.rain + daily["melt"], daily.flow)
            if lag is None:
                raise ValueError(f"No usable rainfall–streamflow response lag for {basin}")
            valleys = flow.index[(flow.le(flow.shift(1)) & flow.lt(flow.shift(-1))).fillna(False)]
        else:
            soil, soil_mean = cached_soil(part)
        for row in part.itertuples():
            features = event_features(row.peak_date, daily, lag, valleys, soil.loc[row.Index], soil_mean, rain_mean)
            ref, first, second = classify(features)
            records.append(dict(event_id=row.event_id, annual_maximum=row.peak_date in amf,
                                reference=ref, first_branch=first, second_branch=second, **features))
        if i % 50 == 0 or i == len(basins):
            print(f"Finished {i}/{len(basins)} basins", flush=True)
    result = data.loc[data.basin_id.isin(basins),
                      KEYS + ["original_class", "new_class", "observed_peak_mm_day"]].merge(
        pd.DataFrame(records), on="event_id", validate="one_to_one")
    args.output.mkdir(parents=True, exist_ok=True)
    save_results(result, args.output)
    result.to_csv(args.output / "events.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
