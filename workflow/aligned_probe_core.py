"""Physical targets for read-only frozen-state probes; no LSTM execution.

SWE loss retains the original temperature screen, even though the short display
name omits it. Wetness percentiles are fitted again INSIDE each Train-CV block.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from workflow.state_probe_core import (ALPHAS, fit_climatology, mismatch_labels,
                              ridge_fit, ridge_path, ridge_predict, seasonal_values)

SWE = "snow_depth_water_equivalent_mean"
PRECIP = "total_precipitation_sum"
TEMP = "temperature_2m_mean"
SOIL = [f"volumetric_soil_water_layer_{i}_mean" for i in (1, 2, 3)]
TARGETS = ("swe_loss_15d", "precip_caravan_day", "antecedent_wetness")
LABELS = {"swe_loss_15d": "Cumulative SWE loss", "precip_caravan_day": "Daily precipitation",
          "antecedent_wetness": "Antecedent soil wetness"}
CLASS_FOR = dict(zip(TARGETS, (1, 2, 3)))
WINDOW_DAYS = 15


def read_caravan(path, swe_unit="mm"):
    columns = ["date", SWE, PRECIP, TEMP, *SOIL]
    data = pd.read_csv(path, usecols=lambda name: name in columns)
    if set(columns) - set(data):
        raise ValueError(f"Missing Caravan fields: {sorted(set(columns)-set(data))}")
    data["date"] = pd.to_datetime(data.date, errors="raise")
    if data.date.isna().any() or data.date.duplicated().any():
        raise ValueError("Caravan dates must be finite and unique")
    data = data.sort_values("date").set_index("date")
    invalid = {}
    for column in columns[1:]:
        values = pd.to_numeric(data[column], errors="coerce")
        bad = ~np.isfinite(values)
        if column in (SWE, PRECIP):
            bad |= values.lt(0)
        elif column in SOIL:
            bad |= ~values.between(0, 1)
        invalid[column] = int(bad.sum())
        data[column] = values.mask(bad)
    if swe_unit == "m":
        data[SWE] *= 1000
    elif swe_unit != "mm":
        raise ValueError("Original SWE unit must be mm or m")
    data = data.reindex(pd.date_range(data.index.min(), data.index.max(), freq="D"))
    data["soil_0_1m"] = data[SOIL].to_numpy(float) @ np.array([.07, .21, .72])
    return data, invalid


def swe_loss_series(daily):
    """Exactly stage-19's 15 observations / 14 internal differences and QC.

    Include t-14 through t, no t-15 value. Require >=90% joint P/T/SWE
    coverage (14/15) and >=80% finite SWE pairs (12/14). No gap bridging.
    Positive losses on days with DAILY MEAN Caravan T>0 C are summed in mm.
    Missing pair contributions are not scaled up to compensate for missingness.
    """
    previous = daily[SWE].shift(1)
    valid_pair = previous.notna() & daily[SWE].notna()
    warm = daily[TEMP].gt(0) & daily[TEMP].notna()
    loss = (previous - daily[SWE]).clip(lower=0).where(valid_pair & warm, 0.)
    total = loss.rolling(WINDOW_DAYS-1, min_periods=WINDOW_DAYS-1).sum()
    pairs = valid_pair.astype(int).rolling(WINDOW_DAYS-1, min_periods=WINDOW_DAYS-1).sum()
    complete = daily[[SWE, TEMP, PRECIP]].notna().all(axis=1)
    coverage = complete.astype(int).rolling(WINDOW_DAYS, min_periods=WINDOW_DAYS).mean()
    eligible = coverage.ge(.90) & pairs.ge(np.ceil((WINDOW_DAYS-1)*.80))
    return total.where(eligible).rename(TARGETS[0])


def antecedent_components(daily):
    """Previous seven FULL calendar days, excluding the endpoint day."""
    components = pd.DataFrame(index=daily.index)
    components["surface"] = daily[SOIL[0]].rolling(7, min_periods=7).mean().shift(1)
    components["root_zone"] = daily.soil_0_1m.rolling(7, min_periods=7).mean().shift(1)
    return components


def monthly_train_cdf(values, train_start, fit_end, minimum_count=30):
    """Train-only extension of the old within-month average-rank percentile.

    Reference values get exactly pandas rank(method='average', pct=True).
    Unseen in-between values get the empirical CDF; ties get average rank.
    The transform is bounded [0,1] and never ranks the validation/Test sample.
    """
    result = pd.Series(np.nan, index=values.index, dtype=float)
    reference = values.loc[train_start:fit_end]
    for month in range(1, 13):
        ref = np.sort(reference[reference.index.month == month].dropna().to_numpy(float))
        if len(ref) < minimum_count:
            continue
        mask = (values.index.month == month) & values.notna()
        x = values.loc[mask].to_numpy(float)
        lo = np.searchsorted(ref, x, side="left")
        hi = np.searchsorted(ref, x, side="right")
        result.loc[mask] = np.where(hi > lo, (lo+hi+1)/2, hi) / len(ref)
    return result


class TargetFactory:
    """One basin/direction, with a separate wetness reference per CV fit end."""
    def __init__(self, daily, train_start):
        self.daily = daily
        self.train_start = pd.Timestamp(train_start)
        self.loss = swe_loss_series(daily)
        self.components = antecedent_components(daily)
        # Derived Train labels must not borrow physical values before Train.
        self.loss.loc[self.train_start:self.train_start+pd.Timedelta(days=13)] = np.nan
        self.components.loc[self.train_start:self.train_start+pd.Timedelta(days=6)] = np.nan
        self.cache = {}

    def series(self, target, fit_end):
        if target == "swe_loss_15d":
            return self.loss
        if target == "precip_caravan_day":
            return self.daily[PRECIP]
        if target != "antecedent_wetness":
            raise ValueError(f"Unknown aligned target: {target}")
        end = pd.Timestamp(fit_end)
        if end not in self.cache:
            ranked = [monthly_train_cdf(self.components[name], self.train_start, end)
                      for name in ("surface", "root_zone")]
            self.cache[end] = pd.concat(ranked, axis=1).max(axis=1, skipna=False)
        return self.cache[end]


def prepare_contexts(table, features, factory, target, train_start, train_end):
    """Same folds, purge, climatology and mismatch as the frozen probe core.

    The sole necessary extension is calling factory.series at EACH fit_end;
    fitting wetness percentiles once on all Train would leak CV information.
    """
    dates = pd.DatetimeIndex(table.date)
    feature_ok = np.logical_and.reduce([np.isfinite(x).all(1) for x in features.values()])
    base_train = (table.split.eq("train") & table.grid & table.status.eq("ok")).to_numpy() & feature_ok
    start = pd.Timestamp(train_start)
    bounds = [(start+pd.DateOffset(years=n)-pd.Timedelta(days=1),
               start+pd.DateOffset(years=n+3)-pd.Timedelta(days=1)) for n in (6, 9, 12)]
    bounds.append((pd.Timestamp(train_end), None))
    contexts, support = [], []
    for fold, (fit_end, val_end) in enumerate(bounds):
        daily = factory.series(target, fit_end)
        reference = daily.loc[train_start:fit_end]
        climate = fit_climatology(reference)
        seasonal = seasonal_values(climate, dates)
        outcome = daily.reindex(dates).to_numpy(float) - seasonal
        ref_y = reference - seasonal_values(climate, reference.index)
        mismatch = mismatch_labels(ref_y, dates)
        fit_mask = base_train & (dates <= fit_end) & np.isfinite(outcome) & np.isfinite(mismatch) & np.isfinite(seasonal)
        val_mask = np.zeros(len(dates), dtype=bool)
        if val_end is not None and fit_mask.any():
            last_fit_row = int(table.loc[fit_mask, "position"].max())
            val_mask = base_train & (dates > fit_end) & (dates <= val_end) & np.isfinite(outcome) & np.isfinite(seasonal)
            # The entire validation input window must start after the last fitting row.
            val_mask &= table.start_position.to_numpy() > last_fit_row
        good = fit_mask.sum() >= 64 and (val_end is None or val_mask.sum() >= 32)
        good = bool(good and np.var(outcome[fit_mask]) > 1e-12 and np.var(mismatch[fit_mask]) > 1e-12)
        support.append({"cv_fold": fold if val_end is not None else "final", "fit_end": str(fit_end.date()),
                        "val_end": str(val_end.date()) if val_end is not None else None,
                        "n_fit": int(fit_mask.sum()), "n_validation": int(val_mask.sum()),
                        "status": "ok" if good else "insufficient_support",
                        "last_fit_row": int(table.loc[fit_mask, "position"].max()) if fit_mask.any() else None,
                        "first_validation_start_row": int(table.loc[val_mask, "start_position"].min()) if val_mask.any() else None})
        contexts.append((outcome, mismatch, seasonal, fit_mask, val_mask, good))
    return feature_ok, contexts, support


def fit_aligned_task(table, features, factory, target, train_start, train_end):
    feature_ok, contexts, support = prepare_contexts(table, features, factory, target, train_start, train_end)
    predictions, fits, cv_rows = {}, {}, []
    for name in [*features, "B+c_mismatched"]:
        x = features["B+c"] if name == "B+c_mismatched" else features[name]
        totals = {alpha: [0., 0] for alpha in ALPHAS}
        valid_folds = 0
        for fold, (outcome, mismatch, seasonal, fit_mask, val_mask, good) in enumerate(contexts[:-1]):
            if not good:
                continue
            valid_folds += 1
            # The mismatch control changes fitting labels. Validation uses the true labels.
            labels = mismatch if name == "B+c_mismatched" else outcome
            for alpha, fit in ridge_path(x[fit_mask], labels[fit_mask], ALPHAS).items():
                residual = ridge_predict(fit, x[val_mask]) - outcome[val_mask]
                sse = float(residual @ residual)
                totals[alpha][0] += sse
                totals[alpha][1] += len(residual)
                cv_rows.append({"readout": name, "cv_fold": fold, "alpha": alpha, "sse": sse, "n": len(residual)})
        outcome, mismatch, seasonal, fit_mask, val_mask, good = contexts[-1]
        if valid_folds < 2 or not good:
            predictions[name] = np.full(len(table), np.nan)
            fits[name] = {"status": "insufficient_cv_or_train_support", "valid_cv_folds": valid_folds}
            continue
        losses = {alpha: value[0]/value[1] for alpha, value in totals.items()}
        best = min(losses.values())
        alpha = max(a for a in ALPHAS if np.isclose(losses[a], best, rtol=1e-10, atol=1e-14))
        labels = mismatch if name == "B+c_mismatched" else outcome
        fit = ridge_fit(x[fit_mask], labels[fit_mask], alpha)
        prediction = np.full(len(table), np.nan)
        prediction[feature_ok] = ridge_predict(fit, x[feature_ok])
        predictions[name] = prediction
        fits[name] = {"status": "ok", "valid_cv_folds": valid_folds, "n_fit": int(fit_mask.sum()),
                      "pooled_cv_mse": losses[alpha], **fit}
    predictions["Seasonal"] = np.zeros(len(table))
    return contexts[-1][0], predictions, cv_rows, fits, support
