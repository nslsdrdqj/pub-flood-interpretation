"""Frozen, outcome-blind dry/wet matching for the precipitation response check."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd


SWE = "snow_depth_water_equivalent_mean"
SOIL = [f"volumetric_soil_water_layer_{i}_mean" for i in (1, 2, 3)]
WEIGHTS = np.array([0.07, 0.21, 0.72])


def caravan_index(directory, requested):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Caravan directory does not exist: {directory}")
    result = {}
    for path in directory.rglob("*.csv"):
        match = re.search(r"(?:^|_)(\d{8})$", path.stem)
        if not match or match.group(1) not in requested:
            continue
        basin = match.group(1)
        if basin in result:
            raise ValueError(f"Duplicate Caravan basin files: {result[basin]} and {path}")
        result[basin] = path
    missing = sorted(set(requested) - set(result))
    if missing:
        raise FileNotFoundError(f"Missing Caravan files for {len(missing)} basins: {missing[:10]}")
    return result


def read_physical(path, swe_unit="mm"):
    columns = ["date", SWE, *SOIL]
    data = pd.read_csv(path, usecols=lambda c: c in columns)
    if set(columns) - set(data.columns):
        raise ValueError(f"Missing Caravan physical fields in {path}: {set(columns) - set(data.columns)}")
    data["date"] = pd.to_datetime(data.date, errors="raise")
    if data.date.duplicated().any() or data.date.isna().any():
        raise ValueError(f"Duplicate/invalid Caravan dates: {path}")
    data = data.sort_values("date").set_index("date")
    for column in columns[1:]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        data.loc[~np.isfinite(data[column]), column] = np.nan
    invalid_swe = data[SWE].lt(0)
    invalid_soil = data[SOIL].lt(0) | data[SOIL].gt(1)
    qa = {"negative_swe_values": int(invalid_swe.sum()),
          "invalid_soil_values": int(invalid_soil.to_numpy().sum()),
          "source_swe_unit": swe_unit, "soil_unit": "m3/m3",
          "soil_depth_m": [0, 0.07, 0.28, 1.0]}
    data.loc[invalid_swe, SWE] = np.nan
    data[SOIL] = data[SOIL].mask(invalid_soil)
    if swe_unit == "m":
        data[SWE] *= 1000
    elif swe_unit != "mm":
        raise ValueError("SWE unit must be mm or m")
    data = data.reindex(pd.date_range(data.index.min(), data.index.max(), freq="D"))
    data["soil_0_1m"] = data[SOIL].to_numpy() @ WEIGHTS
    qa["swe_max_mm"] = float(data[SWE].max()) if data[SWE].notna().any() else None
    return data, qa


def monthly_train_percentile(values, train_start, train_end, min_count=30):
    """Midrank empirical CDF, fitted only inside Train; never ranks Test itself."""
    ranks = pd.Series(np.nan, index=values.index, dtype=float)
    counts = {}
    # Every day of the preceding 10-day state window must belong to Train.
    train = values.loc[pd.Timestamp(train_start) + pd.Timedelta(days=9):train_end]
    for month in range(1, 13):
        reference = np.sort(train[train.index.month == month].dropna().to_numpy(float))
        counts[str(month)] = len(reference)
        if len(reference) < min_count:
            continue
        select = (values.index.month == month) & values.notna()
        query = values.loc[select].to_numpy(float)
        ranks.loc[select] = (np.searchsorted(reference, query, side="left") +
                              np.searchsorted(reference, query, side="right")) / (2 * len(reference))
    return ranks, counts


def build_candidates(raw, physical, split, amount=0.10):
    """Build the fixed 3-day Test grid. Q and predicted outputs never select it."""
    dates = pd.DatetimeIndex(raw.date)
    daily = raw.set_index("date")[["prcp", "tmean", "Q"]].reindex(
        pd.date_range(dates.min(), dates.max(), freq="D"))
    physical = physical.reindex(daily.index)
    p = daily.prcp.where(daily.prcp >= 0)
    t = daily.tmean
    features = pd.DataFrame(index=daily.index)
    features["P3"] = p.rolling(3, min_periods=3).sum()
    features["T3"] = t.rolling(3, min_periods=3).mean()
    features["Pmax3"] = p.rolling(3, min_periods=3).max()
    for lag in (2, 1, 0):
        features[f"rain_fraction_{lag}"] = p.shift(lag) / features.P3.where(features.P3 > 0)
    features["recent10_complete"] = (
        (p.notna() & t.notna()).rolling(10, min_periods=10).sum() == 10)
    features["wetness_raw"] = physical.soil_0_1m.rolling(7, min_periods=7).mean().shift(3)
    features["wetness_percentile"], monthly_counts = monthly_train_percentile(
        features.wetness_raw, split.train.start, split.train.end)
    features["swe_max10_mm"] = physical[SWE].rolling(10, min_periods=10).max()
    features["swe_complete10"] = physical[SWE].rolling(10, min_periods=10).count() == 10
    features["logP3"] = np.log1p(features.P3)
    train = features.loc[pd.Timestamp(split.train.start) + pd.Timedelta(days=2):split.train.end]
    covariates = train.loc[train.P3.ge(1), ["logP3", "T3"]].dropna()
    reference = {"monthly_state_counts": monthly_counts, "covariate_names": ["logP3", "T3"],
                 "covariate_mean": covariates.mean().to_dict(),
                 "covariate_std": covariates.std(ddof=0).to_dict(),
                 "n_covariate_train_dates": len(covariates),
                 "P3_q99": float(train.P3.quantile(0.99)) if train.P3.notna().any() else None,
                 "P1_q99": float(p.loc[split.train.start:split.train.end].quantile(0.99))
                             if p.loc[split.train.start:split.train.end].notna().any() else None}
    if covariates.empty:
        reference["covariate_mean"] = {name: None for name in ("logP3", "T3")}
        reference["covariate_std"] = {name: None for name in ("logP3", "T3")}
    grid = pd.date_range(split.test.start, split.test.end, freq="3D")
    candidates = features.reindex(grid).copy()
    candidates["date"] = candidates.index.strftime("%Y-%m-%d")
    candidates["month"] = candidates.index.month
    candidates["target_position"] = dates.get_indexer(grid)
    candidates["prior_position"] = dates.get_indexer(grid - pd.Timedelta(days=3))
    candidates["Q_observed"] = daily.Q.reindex(grid).to_numpy()
    candidates["Q_observed_prior"] = daily.Q.reindex(grid - pd.Timedelta(days=3)).to_numpy()
    candidates["A_observed"] = (candidates.Q_observed - candidates.Q_observed_prior) / candidates.P3
    candidates["full365_continuous"] = False
    positions = candidates.target_position.to_numpy(int)
    available = positions >= 364
    candidates.loc[available, "full365_continuous"] = (
        (dates[positions[available]] - dates[positions[available] - 364]).days == 364)
    candidates["state"] = np.where(candidates.wetness_percentile.le(0.30), "dry",
                                    np.where(candidates.wetness_percentile.ge(0.70), "wet", "middle"))
    reference_ok = (reference["n_covariate_train_dates"] > 0 and
                    reference["P3_q99"] is not None and reference["P1_q99"] is not None)
    tests = {
        "no_365_row_window": candidates.target_position.ge(364),
        "incomplete_recent10_PT": candidates.recent10_complete.eq(True),
        "missing_train_state_reference": candidates.wetness_percentile.notna(),
        "missing_or_present_snow": candidates.swe_complete10.eq(True) & candidates.swe_max10_mm.lt(1.0),
        "cold_recent_window": candidates.T3.gt(2.0),
        "small_or_missing_rain": candidates.P3.ge(1.0),
        "outside_rain_support": (candidates.P3 * (1 + amount)).le((reference["P3_q99"] or 0) + 1e-9) &
                                (candidates.Pmax3 * (1 + amount)).le((reference["P1_q99"] or 0) + 1e-9) & reference_ok,
        "intermediate_wetness": candidates.state.ne("middle"),
    }
    candidates["exclusion_reason"] = "eligible"
    for reason, ok in tests.items():
        candidates[f"passes_{reason}"] = ok
        first_failure = candidates.exclusion_reason.eq("eligible") & ~ok
        candidates.loc[first_failure, "exclusion_reason"] = reason
    candidates["eligible"] = candidates.exclusion_reason.eq("eligible")
    candidates["state_outside_train_range"] = candidates.wetness_percentile.isin([0.0, 1.0])
    return candidates.reset_index(drop=True), reference


def match_dry_wet(candidates, reference, seed, max_pairs=20):
    """Month-matched greedy nearest neighbours; no control reuse or outcome use."""
    rng = np.random.default_rng(seed)
    records = []
    for month, frame in candidates.loc[candidates.eligible].groupby("month", sort=True):
        wet = frame.loc[frame.state == "wet"].sort_values("date")
        dry = frame.loc[frame.state == "dry"].sort_values("date")
        used = set()
        for index in rng.permutation(wet.index.to_numpy()):
            row = wet.loc[index]
            options = dry.loc[~dry.index.isin(used)]
            if options.empty:
                continue
            valid = np.ones(len(options), dtype=bool)
            distance = np.zeros(len(options), dtype=float)
            for column in ("logP3", "T3"):
                sd = reference["covariate_std"][column]
                delta = options[column].to_numpy(float) - float(row[column])
                if sd is None or not np.isfinite(sd):
                    valid[:] = False
                elif sd < 1e-12:
                    valid &= np.abs(delta) <= 1e-6
                else:
                    standardized = delta / sd
                    valid &= np.abs(standardized) <= 0.5
                    distance += standardized ** 2
            for column in ("rain_fraction_2", "rain_fraction_1", "rain_fraction_0"):
                delta = options[column].to_numpy(float) - float(row[column])
                valid &= np.abs(delta) <= 0.2
                distance += (delta / 0.2) ** 2
            if not valid.any():
                continue
            distance[~valid] = np.inf
            control_index = options.index[int(np.argmin(distance))]
            control = options.loc[control_index]
            used.add(control_index)
            balance = {}
            for name in ("logP3", "T3"):
                sd = reference["covariate_std"][name]
                balance[f"{name}_difference_train_SD"] = (float(row[name] - control[name]) / sd) if sd > 1e-12 else 0.0
            balance["max_rain_fraction_difference"] = max(abs(float(row[c] - control[c]))
                for c in ("rain_fraction_2", "rain_fraction_1", "rain_fraction_0"))
            records.append({"month": int(month), "wet_date": row.date, "dry_date": control.date, **balance,
                            "matching_distance": float(np.sqrt(distance.min())),
                            "wet_P3": float(row.P3), "dry_P3": float(control.P3),
                            "wet_T3": float(row.T3), "dry_T3": float(control.T3),
                            "wet_soil_percentile": float(row.wetness_percentile),
                            "dry_soil_percentile": float(control.wetness_percentile)})
    if not records:
        return pd.DataFrame(columns=["pair_id", "month", "wet_date", "dry_date"])
    matches = pd.DataFrame(records)
    if len(matches) > max_pairs:
        matches = matches.iloc[np.sort(rng.choice(len(matches), max_pairs, replace=False))]
    matches = matches.sort_values(["month", "wet_date", "dry_date"]).reset_index(drop=True)
    matches.insert(0, "pair_id", np.arange(1, len(matches) + 1))
    if matches.wet_date.duplicated().any() or matches.dry_date.duplicated().any():
        raise ValueError("Matched dates were reused")
    return matches


def apply_precipitation_perturbation(dynamic, raw_recent_rain, mean, std, amount=0.10):
    result = np.asarray(dynamic, dtype=np.float32).copy()
    rain = np.asarray(raw_recent_rain, dtype=np.float64)
    if result.shape != (365, 2) or rain.shape != (3,) or not np.isfinite(rain).all() or (rain < 0).any():
        raise ValueError("Need a 365x2 window and three nonnegative daily rain values")
    result[-3:, 0] = ((rain * (1 + amount) - mean) / std).astype(np.float32)
    return result
