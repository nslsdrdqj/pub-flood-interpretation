"""Frozen-window cell-state probes. No rainfall-runoff training or gradients.

Protocol and interpretation: analysis/stage08_state_probing/.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEEDS = (20261016, 20261017, 20261018)
ALPHAS = (0.1, 1.0, 10.0, 100.0)
VERSION = "storage-probe-demo-v1"
FEATURE_NAMES = ["doy_sin", "doy_cos"] + [f"{v}_{n}_rows" for n in (3, 7, 30, 90, 365) for v in ("Psum", "Tmean")]


def select_basins(static, cohort):
    """Two ordered aridity quantiles per fixed static climate stratum; no Q."""
    data = static.copy()
    data["basin_id"] = data.basin_id.astype(str).str.zfill(8)
    if data.basin_id.duplicated().any():
        raise ValueError("Duplicate static basin IDs")
    data = data[data.basin_id.isin(cohort)].copy()
    groups = {"snow_rich": data.frac_snow.ge(.20),
              "wet_snow_poor": data.frac_snow.lt(.10) & data.aridity.lt(1),
              "dry_snow_poor": data.frac_snow.lt(.10) & data.aridity.ge(1)}
    rows = []
    for group, mask in groups.items():
        candidates = data.loc[mask & np.isfinite(data.aridity) & np.isfinite(data.frac_snow)].sort_values(["aridity", "basin_id"])
        if len(candidates) < 2:
            raise ValueError(f"Fewer than two static candidates: {group}")
        for fraction in (1/3, 2/3):
            rank = int(np.floor((len(candidates) - 1) * fraction + .5))
            row = candidates.iloc[rank].to_dict()
            row.update(stratum=group, selection_rank=rank, stratum_candidates=len(candidates))
            rows.append(row)
    result = pd.DataFrame(rows)
    if result.basin_id.nunique() != 6:
        raise ValueError("Static selection did not yield six distinct basins")
    return result


def endpoint_table(dates, events, split):
    dates = pd.DatetimeIndex(dates)
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Input dates must be unique and ordered")
    train = pd.date_range(split.train.start, split.train.end, freq="7D")
    test = pd.date_range(split.test.start, split.test.end, freq="7D")
    peaks = pd.DatetimeIndex(pd.to_datetime(events.peak_date))
    if peaks.has_duplicates or not peaks.to_series().between(split.test.start, split.test.end).all():
        raise ValueError("Duplicate or non-Test peak dates")
    requested = train.union(test).union(peaks).sort_values()
    frame = pd.DataFrame({"date": requested, "grid": requested.isin(train.union(test)),
                          "peak": requested.isin(peaks), "split": np.where(requested.isin(train), "train", "test")})
    frame["event_id"] = frame.date.map(dict(zip(pd.to_datetime(events.peak_date), events.event_id))).fillna("")
    pos = dates.get_indexer(requested)
    frame["position"] = pos
    frame["start_position"] = pos - 364
    frame["status"] = np.where(pos < 0, "missing_input_date", np.where(pos < 364, "short_window", "ok"))
    frame["window_start_date"] = pd.NaT
    frame["full365_continuous"] = False
    good = pos >= 364
    frame.loc[good, "window_start_date"] = dates[pos[good] - 364].values
    frame.loc[good, "full365_continuous"] = (dates[pos[good]] - dates[pos[good] - 364]).days == 364
    crossed = (frame.split == "train") & good & (frame.window_start_date < pd.Timestamp(split.train.start))
    frame.loc[crossed, "status"] = "window_crosses_train_start"
    return frame


def baseline_features(dynamic_raw, positions, dates):
    """Exactly the imputed original 365 retained rows; no calendar filling."""
    values = np.asarray(dynamic_raw, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("Baseline inputs must be finite P/T")
    dates = pd.DatetimeIndex(dates)
    phase = 2 * np.pi * season_day(dates) / 365
    columns = [np.sin(phase), np.cos(phase)]
    cumulative = np.vstack([np.zeros(2), np.cumsum(values, axis=0)])
    for length in (3, 7, 30, 90, 365):
        aggregate = cumulative[positions + 1] - cumulative[positions - length + 1]
        columns.extend([aggregate[:, 0], aggregate[:, 1] / length])
    return np.column_stack(columns)


def extract_states(model, dynamic, static, positions, device, batch_size=64, progress=None):
    """Independent zero-reset 365-row windows; returns c, h and original Q head."""
    import torch
    model.eval()
    c_values, h_values, q_values = [], [], []
    with torch.inference_mode():
        for offset in range(0, len(positions), batch_size):
            ends = positions[offset:offset + batch_size]
            if np.any(ends < 364):
                raise ValueError("A state window has fewer than 365 retained rows")
            x = torch.as_tensor(np.stack([dynamic[p-364:p+1] for p in ends]), dtype=torch.float32, device=device)
            s = None
            inputs = x
            if model.config.static_input_size:
                s = torch.as_tensor(static, dtype=torch.float32, device=device).expand(len(ends), -1)
                inputs = torch.cat([x, s[:, None].expand(-1, 365, -1)], dim=-1)
            output, (h, c) = model.lstm(inputs)
            q = model.head(model.dropout(output[:, -1]))
            if offset == 0:
                replay = model(x, s)
                if not torch.allclose(q, replay, rtol=1e-5, atol=1e-6):
                    raise ValueError("State extraction changes original Q forward")
            c_values.append(c[0].cpu().numpy())
            h_values.append(h[0].cpu().numpy())
            q_values.append(q[:, 0].cpu().numpy())
            if progress is not None:
                progress.update(len(ends))
    width = model.config.hidden_size
    return (np.concatenate(c_values) if c_values else np.empty((0, width)),
            np.concatenate(h_values) if h_values else np.empty((0, width)),
            np.concatenate(q_values) if q_values else np.empty(0))


def season_day(dates):
    """Non-leap reference calendar; Feb29 separately interpolated in lookup."""
    dates = pd.DatetimeIndex(dates)
    result = np.array([pd.Timestamp(2001, d.month, min(d.day, 28) if d.month == 2 else d.day).dayofyear - 1 for d in dates], dtype=np.int64)
    return result


def fit_climatology(daily):
    valid = daily.dropna()
    valid = valid.loc[~((valid.index.month == 2) & (valid.index.day == 29))]
    phase = season_day(valid.index)
    years = valid.index.year + (valid.index.month >= 10)
    result = np.full(365, np.nan)
    for day in range(365):
        distance = np.abs(phase - day)
        choose = np.minimum(distance, 365-distance) <= 15
        if choose.sum() >= 60 and len(np.unique(years[choose])) >= 3:
            result[day] = valid.to_numpy()[choose].mean()
    return result


def seasonal_values(climate, dates):
    dates = pd.DatetimeIndex(dates)
    result = climate[season_day(dates)].copy()
    leap = (dates.month == 2) & (dates.day == 29)
    result[leap] = (climate[58] + climate[59]) / 2
    return result


def mismatch_labels(daily, dates):
    """Only source labels in this fit block; next available water year, same MMDD."""
    daily = daily.sort_index()
    years = daily.index.year + (daily.index.month >= 10)
    unique = np.sort(np.unique(years))
    result = np.full(len(dates), np.nan)
    if len(unique) < 2:
        return result
    mapping = dict(zip(unique, np.roll(unique, -1)))
    for i, date in enumerate(pd.DatetimeIndex(dates)):
        if date.month == 2 and date.day == 29:
            continue
        year = date.year + (date.month >= 10)
        if year not in mapping:
            continue
        mapped_year = int(mapping[year]) - (date.month >= 10)
        replacement = pd.Timestamp(mapped_year, date.month, date.day)
        result[i] = daily.get(replacement, np.nan)
    return result


def ridge_path(x, y, alphas):
    """Train-only X/y scaling, unpenalized intercept, conventional L2 Ridge."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or len(x) != len(y):
        raise ValueError("Invalid Ridge fit values")
    x_mean, x_std = x.mean(0), x.std(0)
    x_std = np.where(x_std > 1e-12, x_std, 1.)
    y_mean, y_std = float(y.mean()), float(y.std())
    if y_std ** 2 <= 1e-12:
        raise ValueError("train_target_variance_too_small")
    z = (x - x_mean) / x_std
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    projected = u.T @ ((y-y_mean)/y_std)
    return {alpha: {"coef": vt.T @ ((s / (s*s + alpha)) * projected),
                    "x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std, "alpha": alpha}
            for alpha in alphas}


def ridge_fit(x, y, alpha):
    return ridge_path(x, y, [alpha])[alpha]


def ridge_predict(fit, x):
    return (((x - fit["x_mean"]) / fit["x_std"]) @ fit["coef"]) * fit["y_std"] + fit["y_mean"]


def scores(y, prediction):
    good = np.isfinite(y) & np.isfinite(prediction)
    a, b = np.asarray(y)[good], np.asarray(prediction)[good]
    n = len(a)
    variance = float(np.var(a)) if n else np.nan
    mse = float(np.mean((a-b)**2)) if n else np.nan
    return {"n": n, "target_variance": variance, "mse": mse,
            "RMSE": np.sqrt(mse), "R2": 1 - mse/variance if n >= 2 and variance > 1e-12 else np.nan,
            "r": float(np.corrcoef(a, b)[0, 1]) if n >= 2 and variance > 1e-12 and np.var(b) > 1e-12 else np.nan,
            "metric_status": "ok" if n >= 2 and variance > 1e-12 else "insufficient_or_constant_target"}


def snow_support(daily):
    valid = daily.dropna()
    years = valid.index.year + (valid.index.month >= 10)
    counts = valid.ge(1).groupby(years).sum()
    return {"eligible": bool((counts >= 10).sum() >= 3 and np.var(np.log1p(valid)) > 1e-12),
            "years_with_10_snow_days": int((counts >= 10).sum()), "n_valid_train_days": len(valid)}


def fit_task(table, daily, features, train_start, train_end, task):
    """Fit all readouts independently for raw/anomaly tasks; never tune on Test.

    features = B, c, B+c and B+random_*; mismatch uses B+c with Train labels
    cyclically rematched across water years. Same valid fit dates for all.
    Returns predictions, CV rows, models and support rows.
    """
    dates = pd.DatetimeIndex(table.date)
    y = daily.reindex(dates).to_numpy(float)
    feature_ok = np.logical_and.reduce([np.isfinite(x).all(1) for x in features.values()])
    base_train = (table.split.eq("train") & table.grid & table.status.eq("ok")).to_numpy() & feature_ok
    cv_rows, support, contexts = [], [], []
    starts = pd.Timestamp(train_start)
    bounds = [(starts + pd.DateOffset(years=n) - pd.Timedelta(days=1),
               starts + pd.DateOffset(years=n+3) - pd.Timedelta(days=1)) for n in (6, 9, 12)]
    bounds.append((pd.Timestamp(train_end), None))
    for fold, (fit_end, val_end) in enumerate(bounds):
        reference = daily.loc[train_start:fit_end]
        climate = fit_climatology(reference)
        seasonal = seasonal_values(climate, dates)
        outcome = y - seasonal if task == "anomaly" else y.copy()
        ref_y = reference - seasonal_values(climate, reference.index) if task == "anomaly" else reference
        mismatched = mismatch_labels(ref_y, dates)
        fit_mask = base_train & (dates <= fit_end) & np.isfinite(outcome) & np.isfinite(mismatched) & np.isfinite(seasonal)
        val_mask = np.zeros(len(dates), dtype=bool)
        if val_end is not None and fit_mask.any():
            last_fit_row = int(table.loc[fit_mask, "position"].max())
            val_mask = base_train & (dates > fit_end) & (dates <= val_end) & np.isfinite(outcome) & np.isfinite(seasonal)
            val_mask &= table.start_position.to_numpy() > last_fit_row
        good = fit_mask.sum() >= 64 and (val_end is None or val_mask.sum() >= 32)
        good = bool(good and np.var(outcome[fit_mask]) > 1e-12 and np.var(mismatched[fit_mask]) > 1e-12)
        support.append({"cv_fold": fold if val_end is not None else "final", "fit_end": str(fit_end.date()),
                        "val_end": str(val_end.date()) if val_end is not None else "",
                        "n_fit": int(fit_mask.sum()), "n_validation": int(val_mask.sum()), "status": "ok" if good else "insufficient_support",
                        "last_fit_row": int(table.loc[fit_mask, "position"].max()) if fit_mask.any() else None,
                        "first_validation_start_row": int(table.loc[val_mask, "start_position"].min()) if val_mask.any() else None})
        contexts.append((outcome, mismatched, seasonal, fit_mask, val_mask, good))
    names = list(features) + ["B+c_mismatched"]
    predictions, fits = {}, {}
    for name in names:
        x = features["B+c"] if name == "B+c_mismatched" else features[name]
        valid_folds = 0
        totals = {a: [0., 0] for a in ALPHAS}
        for fold, (outcome, mismatch, seasonal, fit_mask, val_mask, good) in enumerate(contexts[:-1]):
            if not good:
                continue
            target = mismatch if name == "B+c_mismatched" else outcome
            valid_folds += 1
            paths = ridge_path(x[fit_mask], target[fit_mask], ALPHAS)
            for alpha, fit in paths.items():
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
        loss = {a: totals[a][0]/totals[a][1] for a in ALPHAS}
        best_loss = min(loss.values())
        alpha = max(a for a in ALPHAS if np.isclose(loss[a], best_loss, rtol=1e-10, atol=1e-14))
        target = mismatch if name == "B+c_mismatched" else outcome
        fit = ridge_fit(x[fit_mask], target[fit_mask], alpha)
        prediction = np.full(len(table), np.nan)
        prediction[feature_ok] = ridge_predict(fit, x[feature_ok])
        predictions[name] = prediction
        fits[name] = {"status": "ok", "valid_cv_folds": valid_folds, "n_fit": int(fit_mask.sum()),
                      "pooled_cv_mse": loss[alpha], **fit}
    outcome, _, seasonal, _, _, _ = contexts[-1]
    predictions["Seasonal"] = np.zeros(len(table)) if task == "anomaly" else seasonal
    return outcome, predictions, cv_rows, fits, support, seasonal
