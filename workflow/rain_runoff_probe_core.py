"""Event-response labels and frozen-state readouts; never trains a runoff model.

All thresholds are operational, prespecified definitions, not calibrated on Test.
See README.md for interpretation limits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from workflow.state_probe_core import ALPHAS, SEEDS, ridge_path, ridge_predict, scores, season_day

VERSION = "pre-rain-event-response-v1"
VARIANTS = {"lh7": ("lh", 7), "lh3": ("lh", 3), "lh14": ("lh", 14), "line7": ("line", 7)}
METHODS = ["B", "B+c", *[f"B+random_{s}" for s in SEEDS], "B+Qpre", "B+Qpre+c",
           *[f"B+Qpre+random_{s}" for s in SEEDS], "B+c_mismatched"]
SETTINGS = {"wet_day_mm": 1., "dry_gap_days": 2, "minimum_event_P_mm": 5.,
            "LH_alpha": .925, "LH_passes": 3, "filter_edge_days": 30,
            "snow_free_threshold_mm": 1., "snow_antecedent_days": 7,
            "minimum_train_events": 64, "minimum_cv_events": 16,
            "minimum_cv_folds": 2, "minimum_main_test_events": 10,
            "mismatch_max_doy_distance": 30}
GROUPS = ("rain_free_all", "rain_free_floods", "rain_free_c1", "rain_free_c2",
          "rain_free_c3", "rain_free_uncut", "unscreened_all")


def daily_frame(frame):
    """Q already mm/day from the project's original read_basin_frame."""
    frame = frame.set_index("date")[["prcp", "tmean", "Q"]].sort_index().copy()
    if frame.index.has_duplicates or frame.empty:
        raise ValueError("Duplicate dates or empty CAMELS data")
    frame = frame.reindex(pd.date_range(frame.index.min(), frame.index.max(), freq="D"))
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame["prcp"] = frame.prcp.where(frame.prcp >= 0)
    frame["Q"] = frame.Q.where(frame.Q >= 0)
    return frame


def rain_events(daily):
    """Wet spells separated by >=2 known dry days; missing days are not dry."""
    p = daily.prcp.to_numpy(float)
    wet = np.flatnonzero(p >= SETTINGS["wet_day_mm"])
    columns = ["storm_id", "rain_start", "rain_end", "pre_date", "next_start", "P_event",
               "P_max", "rain_duration", "T_event", "rain_boundary_ok"]
    if not len(wet):
        return pd.DataFrame(columns=columns)
    spells, start, end = [], int(wet[0]), int(wet[0])
    for position in wet[1:]:
        if position-end <= SETTINGS["dry_gap_days"] and np.isfinite(p[end:position+1]).all():
            end = int(position)
        else:
            spells.append((start, end))
            start = end = int(position)
    spells.append((start, end))
    rows = []
    for k, (start, end) in enumerate(spells):
        before, after = p[max(0, start-2):start], p[end+1:end+3]
        boundary = (len(before) == len(after) == 2 and np.isfinite(before).all()
                    and np.isfinite(after).all() and (before < 1).all() and (after < 1).all())
        temperature = daily.tmean.iloc[start:end+1].to_numpy(float)
        rows.append(dict(storm_id=daily.index[start].strftime("%Y-%m-%d"),
            rain_start=daily.index[start], rain_end=daily.index[end],
            pre_date=daily.index[start]-pd.Timedelta(days=1),
            next_start=daily.index[spells[k+1][0]] if k+1 < len(spells) else pd.NaT,
            P_event=float(p[start:end+1].sum()), P_max=float(p[start:end+1].max()),
            rain_duration=end-start+1, T_event=float(temperature.mean()) if np.isfinite(temperature).all() else np.nan,
            rain_boundary_ok=bool(boundary)))
    return pd.DataFrame(rows, columns=columns)


def lyne_hollick(q, alpha=.925):
    """Three-pass baseflow, each finite segment independent, no gap bridging.

    quick[t]=alpha*quick[t-1]+(1+alpha)/2*(flow[t]-flow[t-1]);
    constrain quick to [0,flow], pass the residual baseflow to the next pass.
    """
    q = np.asarray(q, float)
    result = np.full(len(q), np.nan)
    starts = np.flatnonzero(np.isfinite(q) & np.r_[True, ~np.isfinite(q[:-1])])
    for start in starts:
        end = start
        while end < len(q) and np.isfinite(q[end]):
            end += 1
        flow = q[start:end].copy()
        if (flow < 0).any():
            raise ValueError("Negative Q must be missing before baseflow filtering")
        for reverse in (False, True, False):
            values = flow[::-1] if reverse else flow
            fast = np.zeros(len(values))
            for i in range(1, len(values)):
                fast[i] = np.clip(alpha*fast[i-1]+(1+alpha)/2*(values[i]-values[i-1]), 0, values[i])
            flow = (values-fast)[::-1] if reverse else values-fast
        result[start:end] = flow
    return result


def segment_interior(q, edge=30):
    valid = np.isfinite(np.asarray(q, float))
    result = np.zeros(len(valid), bool)
    starts = np.flatnonzero(valid & np.r_[True, ~valid[:-1]])
    for start in starts:
        end = start
        while end < len(valid) and valid[end]:
            end += 1
        if end-start > 2*edge:
            result[start+edge:end-edge] = True
    return result


def response_end(event, tail):
    intended = event.rain_end + pd.Timedelta(days=tail)
    cut = pd.notna(event.next_start) and event.next_start <= intended
    return (event.next_start-pd.Timedelta(days=1) if cut else intended), bool(cut)


class EventTargets:
    """Rebuild filtered labels inside each Train/CV/Test block independently."""
    def __init__(self, daily, events, swe):
        self.daily, self.events, self.swe = daily, events, swe
        self.cache = {}

    def block(self, start, end, variant):
        key = str(start), str(end), variant
        if key in self.cache:
            return self.cache[key]
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        method, tail = VARIANTS[variant]
        daily = self.daily.loc[start:end]
        q = daily.Q.to_numpy(float)
        base = lyne_hollick(q) if method == "lh" else None
        interior = segment_interior(q, SETTINGS["filter_edge_days"])
        rows = []
        for event in self.events.itertuples():
            stop, cut = response_end(event, tail)
            row = dict(storm_id=event.storm_id, response_end=stop, next_storm_cut=cut,
                       tail_days=int((stop-event.rain_end).days), coefficient=np.nan,
                       R_event=np.nan, tail_P=np.nan, snow_status="snow_unknown", target_status="outside_block")
            if event.pre_date < start or stop > end or event.rain_start > end:
                rows.append(row)
                continue
            window = pd.date_range(event.rain_start, stop, freq="D")
            positions = daily.index.get_indexer(window)
            snow_dates = pd.date_range(event.rain_start-pd.Timedelta(days=7), stop, freq="D")
            snow = self.swe.reindex(snow_dates).to_numpy(float)
            if np.isfinite(snow).all() and len(snow):
                row["snow_status"] = "snow_free" if (snow < 1).all() else "snow_present"
            if not event.rain_boundary_ok:
                reason = "rain_boundary_unknown"
            elif not np.isfinite(event.P_event) or event.P_event < SETTINGS["minimum_event_P_mm"]:
                reason = "event_P_below_5mm"
            elif (positions < 0).any() or not np.isfinite(q[positions]).all():
                reason = "missing_Q"
            elif not interior[positions].all():
                reason = "Q_segment_or_block_edge_30d"
            elif not np.isfinite(self.daily.prcp.reindex(window).to_numpy(float)).all():
                reason = "missing_P_in_response"
            else:
                observed = q[positions]
                if method == "line":
                    prior = daily.Q.get(event.pre_date, np.nan)
                    if not np.isfinite(prior):
                        row["target_status"] = "missing_prior_Q_for_line"
                        rows.append(row)
                        continue
                    baseline = np.minimum(observed, np.linspace(prior, observed[-1], len(window)+1)[1:])
                else:
                    baseline = base[positions]
                volume = float(np.maximum(observed-baseline, 0).sum())
                row.update(R_event=volume, coefficient=volume/event.P_event,
                           tail_P=float(self.daily.prcp.loc[event.rain_end+pd.Timedelta(days=1):stop].sum()))
                reason = "ok"
            row["target_status"] = reason
            rows.append(row)
        result = pd.DataFrame(rows, columns=["storm_id", "response_end", "next_storm_cut", "tail_days",
            "coefficient", "R_event", "tail_P", "snow_status", "target_status"])
        self.cache[key] = result
        return result


def mismatched_event_labels(events, y, mask):
    """Train-only next-water-year nearest seasonal event; label values never select."""
    dates = pd.DatetimeIndex(events.rain_start)
    years = dates.year + (dates.month >= 10)
    days = season_day(dates)
    eligible = np.flatnonzero(mask & np.isfinite(y))
    result, sources = np.full(len(y), np.nan), np.full(len(y), -1, dtype=int)
    available = np.sort(np.unique(years[eligible]))
    if len(available) < 2:
        return result, sources
    mapped = dict(zip(available, np.roll(available, -1)))
    for i in eligible:
        candidates = eligible[years[eligible] == mapped[years[i]]]
        distance = np.abs(days[candidates]-days[i])
        distance = np.minimum(distance, 365-distance)
        j = int(np.argmin(distance))
        if distance[j] <= SETTINGS["mismatch_max_doy_distance"]:
            sources[i] = candidates[j]
            result[i] = y[candidates[j]]
    return result, sources


def event_features(B, events, response_days=None, tail_P=None):
    columns = [B, events[["P_event", "P_max", "rain_duration", "T_event"]].to_numpy(float)]
    if response_days is not None:
        columns.extend([np.asarray(response_days)[:, None], np.asarray(tail_P)[:, None]])
    return np.column_stack(columns)


def fit_event_readouts(events, states, factory, split, variant, role):
    """Raw event C, expanding Train-only CV and purged state/response windows."""
    state, head = states[role+"_trained"], states[role+"_Qpre"][:, None]
    stops = [response_end(event, VARIANTS[variant][1])[0] for event in events.itertuples()]
    response_days = [(stop-event.rain_start).days+1 for stop, event in zip(stops, events.itertuples())]
    tail_P = []
    for stop, event in zip(stops, events.itertuples()):
        tail_dates = pd.date_range(event.rain_end+pd.Timedelta(days=1), stop, freq="D")
        values = factory.daily.prcp.reindex(tail_dates).to_numpy(float)
        tail_P.append(float(values.sum()) if np.isfinite(values).all() else np.nan)
    B = event_features(states["Bpre"], events, response_days, tail_P)
    Bq = np.column_stack([B, head])
    features = {"B": B, "B+c": np.column_stack([B, state]), "B+Qpre": Bq,
                "B+Qpre+c": np.column_stack([Bq, state])}
    for seed in SEEDS:
        random = states[f"{role}_random_{seed}"]
        features[f"B+random_{seed}"] = np.column_stack([B, random])
        features[f"B+Qpre+random_{seed}"] = np.column_stack([Bq, random])
    # Identical finite state/input events for Regional/Local and every readout.
    ok = events.state_status.eq("ok").to_numpy() & np.isfinite(B).all(1)
    for name, values in states.items():
        ok &= np.isfinite(values).all(1) if values.ndim == 2 else np.isfinite(values)
    contexts, support, cv_rows = [], [], []
    train_start, train_end = pd.Timestamp(split.train.start), pd.Timestamp(split.train.end)
    bounds = [(train_start+pd.DateOffset(years=n)-pd.Timedelta(days=1),
               train_start+pd.DateOffset(years=n+3)-pd.Timedelta(days=1)) for n in (6, 9, 12)]
    bounds.append((train_end, None))
    dates = pd.DatetimeIndex(events.pre_date)
    for fold, (fit_end, val_end) in enumerate(bounds):
        labels = factory.block(train_start, fit_end, variant)
        y = labels.coefficient.to_numpy(float)
        fit_mask = ok & np.isfinite(y) & labels.snow_status.eq("snow_free").to_numpy() & events.split.eq("train").to_numpy()
        mismatch, sources = mismatched_event_labels(events, y, fit_mask)
        fit_mask &= np.isfinite(mismatch)
        validation, target_validation = np.zeros(len(events), bool), np.full(len(events), np.nan)
        last_response = labels.loc[fit_mask, "response_end"].max() if fit_mask.any() else pd.NaT
        if val_end is not None:
            valid_labels = factory.block(fit_end+pd.Timedelta(days=1), val_end, variant)
            target_validation = valid_labels.coefficient.to_numpy(float)
            validation = (ok & np.isfinite(target_validation) & valid_labels.snow_status.eq("snow_free").to_numpy()
                          & events.split.eq("train").to_numpy() & (dates > fit_end) & (dates <= val_end))
            if pd.notna(last_response):
                validation &= (pd.DatetimeIndex(events.window_start_date) > last_response)
            else:
                validation[:] = False
        good = bool(fit_mask.sum() >= SETTINGS["minimum_train_events"] and
                    (val_end is None or validation.sum() >= SETTINGS["minimum_cv_events"]) and
                    np.var(y[fit_mask]) > 1e-12 and np.var(mismatch[fit_mask]) > 1e-12)
        support.append(dict(cv_fold=fold if val_end is not None else "final", fit_end=str(fit_end.date()),
            val_end=str(val_end.date()) if val_end is not None else "", n_fit=int(fit_mask.sum()),
            n_validation=int(validation.sum()), status="ok" if good else "insufficient_support",
            last_fit_response_end=str(last_response),
            first_validation_window_start=str(events.loc[validation, "window_start_date"].min()),
            mismatch_max_source_start=str(events.loc[sources[sources >= 0], "rain_start"].max()) if (sources >= 0).any() else ""))
        contexts.append((y, mismatch, fit_mask, target_validation, validation, good))
    predictions, models = {}, {}
    for name in METHODS:
        x = features["B+c"] if name == "B+c_mismatched" else features[name]
        totals = {alpha: [0., 0] for alpha in ALPHAS}
        valid_folds = 0
        for fold, (y, mismatch, fit_mask, val_y, validation, good) in enumerate(contexts[:-1]):
            if not good:
                continue
            valid_folds += 1
            target = mismatch if name == "B+c_mismatched" else y
            for alpha, model in ridge_path(x[fit_mask], target[fit_mask], ALPHAS).items():
                residual = ridge_predict(model, x[validation])-val_y[validation]
                sse = float(residual @ residual)
                totals[alpha][0] += sse
                totals[alpha][1] += len(residual)
                cv_rows.append(dict(readout=name, cv_fold=fold, alpha=alpha, sse=sse, n=len(residual)))
        y, mismatch, fit_mask, _, _, good = contexts[-1]
        prediction = np.full(len(events), np.nan)
        if valid_folds < SETTINGS["minimum_cv_folds"] or not good:
            models[name] = dict(status="insufficient_cv_or_train_support", valid_cv_folds=valid_folds)
        else:
            losses = {a: totals[a][0]/totals[a][1] for a in ALPHAS}
            minimum = min(losses.values())
            alpha = max(a for a in ALPHAS if np.isclose(losses[a], minimum, rtol=1e-10, atol=1e-14))
            target = mismatch if name == "B+c_mismatched" else y
            model = ridge_path(x[fit_mask], target[fit_mask], [alpha])[alpha]
            prediction[ok] = ridge_predict(model, x[ok])
            models[name] = dict(status="ok", valid_cv_folds=valid_folds, n_fit=int(fit_mask.sum()),
                                pooled_cv_mse=losses[alpha], **model)
        predictions[name] = prediction
    return predictions, models, pd.DataFrame(support), pd.DataFrame(cv_rows)


def score_readouts(events, labels, predictions, models):
    """All readouts/roles must use the same eligible Test events (runner checks)."""
    y = labels.coefficient.to_numpy(float)
    common = events.split.eq("test").to_numpy() & np.isfinite(y)
    supported = [name for name in METHODS if models[name]["status"] == "ok"]
    for name in supported:
        common &= np.isfinite(predictions[name])
    if not supported:
        common[:] = False
    snow = labels.snow_status.eq("snow_free").to_numpy()
    rows = []
    for group in GROUPS:
        select = common.copy()
        if group != "unscreened_all":
            select &= snow
        if group == "rain_free_floods":
            select &= events.n_original_peaks.to_numpy() > 0
        if group.startswith("rain_free_c") and group != "rain_free_uncut":
            select &= events["has_class_"+group[-1]].to_numpy(bool)
        if group == "rain_free_uncut":
            select &= ~labels.next_storm_cut.to_numpy(bool)
        baseline = scores(y[select], predictions["B"][select])
        headbase = scores(y[select], predictions["B+Qpre"][select])
        for name in METHODS:
            available = name in supported and "B" in supported
            metric = scores(y[select], predictions[name][select]) if available else scores(np.array([]), np.array([]))
            mse = metric["mse"]
            denominator, head_denominator = baseline["mse"], headbase["mse"]
            rows.append(dict(population=group, readout=name, **metric,
                MAE=float(np.mean(np.abs(y[select]-predictions[name][select]))) if available and select.any() else np.nan,
                baseline_mse=denominator, Qpre_baseline_mse=head_denominator,
                gain_vs_B=1-mse/denominator if available and denominator > 1e-12 else np.nan,
                gain_vs_Qpre=1-mse/head_denominator if available and "B+Qpre" in supported and head_denominator > 1e-12 else np.nan,
                fit_status=models[name]["status"]))
    return pd.DataFrame(rows), common
