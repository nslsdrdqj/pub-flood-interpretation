"""Pure-data helpers for the fixed Regional-seen/Local attribution comparison."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


PROTOCOL_VERSION = "paired-fixed-context-eg-v1"
SCENARIOS = ("early_to_late", "late_to_early")
METRICS = ("P_share", "L90_steps")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    atomic_write(path, lambda stream: stream.write(
        (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")))


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=".paired_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            writer(stream)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def atomic_csv(path, frame):
    atomic_write(path, lambda stream: stream.write(
        frame.to_csv(index=False).encode("utf-8-sig")))


def basin_id(value):
    text = str(value).strip()
    if not text.isdigit() or len(text) > 8:
        raise ValueError(f"Invalid basin ID: {value!r}")
    return text.zfill(8)


def regional_seen_fold(target_fold):
    if int(target_fold) not in range(1, 11):
        raise ValueError("Target fold must be 1..10")
    return ((int(target_fold) - 5) % 10) + 1


def load_catalog(events_file, basin_file, scenarios=SCENARIOS,
                 expected_basins=370, expected_events=46440):
    basins = pd.read_csv(basin_file, dtype={"basin_id": str})
    if "basin_id" not in basins:
        raise ValueError("Basin list needs basin_id")
    ids = basins.basin_id.map(basin_id)
    if ids.duplicated().any() or (expected_basins and len(ids) != expected_basins):
        raise ValueError("Basin list has duplicates or an unexpected basin count")
    events = pd.read_csv(events_file, dtype={"basin_id": str})
    if not {"scenario", "basin_id", "peak_date"}.issubset(events.columns):
        raise ValueError("Events need scenario, basin_id, peak_date")
    events["basin_id"] = events.basin_id.map(basin_id)
    events["peak_date"] = pd.to_datetime(events.peak_date, errors="raise").dt.strftime("%Y-%m-%d")
    events = events[events.basin_id.isin(ids)].copy()
    if not set(events.scenario).issubset(SCENARIOS):
        raise ValueError("Unexpected scenario in event catalog")
    keys = events.scenario + "|" + events.basin_id + "|" + events.peak_date
    if keys.duplicated().any():
        raise ValueError("Duplicate event key")
    if "event_id" in events and not np.array_equal(events.event_id.astype(str).values, keys.values):
        raise ValueError("Existing event_id does not match scenario|basin|date")
    events["event_id"] = keys
    if expected_events and len(events) != expected_events:
        raise ValueError(f"Expected {expected_events} original events, found {len(events)}")
    events = events[events.scenario.isin(scenarios)].copy()
    for scenario in scenarios:
        if set(events.loc[events.scenario == scenario, "basin_id"]) != set(ids):
            raise ValueError(f"{scenario} does not cover the fixed basin list")
    if "new_class" not in events:
        events["new_class"] = 0
    return events.sort_values(["scenario", "basin_id", "peak_date"]).reset_index(drop=True)


def attribution_metrics(attribution, dates=None, near_zero=0.0):
    values = np.asarray(attribution, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("Attribution must have shape [explained rows, P/T]")
    if not np.isfinite(values).all():
        return {"status": "nonfinite_attribution", "P_share": np.nan, "L90_steps": np.nan,
                "total_abs_mm_day": np.nan, "L90_calendar_days": np.nan, "L90_start_date": None}
    absolute = np.abs(values)
    total = float(absolute.sum())
    if total <= near_zero:
        return {"status": "zero_or_near_zero_attribution", "P_share": np.nan,
                "L90_steps": np.nan, "total_abs_mm_day": total, "L90_calendar_days": np.nan,
                "L90_start_date": None}
    recent = absolute.sum(axis=1)[::-1]
    position = int(np.searchsorted(np.cumsum(recent), 0.9 * total, side="left"))
    lag = min(position + 1, len(values))
    span = np.nan
    start_date = None
    if dates is not None:
        days = np.asarray(dates, dtype="datetime64[D]")
        if len(days) != len(values) or np.isnat(days).any() or (np.diff(days) <= np.timedelta64(0, "D")).any():
            raise ValueError("Explained dates must be strictly increasing and match attribution")
        span = int((days[-1] - days[-lag]).astype(int)) + 1
        start_date = str(days[-lag])
    return {"status": "ok", "P_share": float(absolute[:, 0].sum() / total),
            "L90_steps": lag, "total_abs_mm_day": total, "L90_calendar_days": span,
            "L90_start_date": start_date}


def paired_metrics(regional, local, dates=None, near_zero=0.0):
    r = attribution_metrics(regional, dates, near_zero)
    l = attribution_metrics(local, dates, near_zero)
    result = {f"regional_{key}": value for key, value in r.items()}
    result.update({f"local_{key}": value for key, value in l.items()})
    result["pair_status"] = "ok" if r["status"] == l["status"] == "ok" else "invalid_attribution"
    for metric in METRICS:
        delta = r[metric] - l[metric]
        result[f"delta_{metric}"] = delta
        result[f"abs_delta_{metric}"] = abs(delta)
    return result


def aggregate_events(events, by_class=False):
    keys = ["scenario", "basin_id"] + (["new_class"] if by_class else [])
    rows = []
    valid = events[events.pair_status == "ok"]
    for group, frame in valid.groupby(keys, sort=True):
        row = dict(zip(keys, group))
        row["n_events"] = len(frame)
        row["target_fold"] = int(frame.target_fold.iloc[0])
        row["regional_fold"] = int(frame.regional_fold.iloc[0])
        for metric in METRICS:
            for prefix in ("regional", "local", "delta", "abs_delta"):
                row[f"{prefix}_{metric}_median"] = float(frame[f"{prefix}_{metric}"].median())
            for q, name in ((0.25, "q25"), (0.75, "q75")):
                row[f"delta_{metric}_{name}"] = float(frame[f"delta_{metric}"].quantile(q))
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_median(values, repeats=2000, seed=20261016):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, np.nan
    if repeats < 1:
        raise ValueError("Bootstrap repeats must be positive")
    rng = np.random.default_rng(seed)
    draws = np.median(values[rng.integers(0, len(values), size=(repeats, len(values)))], axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(np.median(values)), float(lo), float(hi)


def summary_table(basins, repeats=2000, seed=20261016):
    rows = []
    if basins.empty:
        return pd.DataFrame()
    for scenario, frame in basins.groupby("scenario", sort=True):
        for metric in METRICS:
            signed, lo, hi = bootstrap_median(frame[f"delta_{metric}_median"], repeats, seed)
            absolute, alo, ahi = bootstrap_median(frame[f"abs_delta_{metric}_median"], repeats, seed)
            rows.append({"scenario": scenario, "metric": metric, "n_basins": len(frame),
                         "n_events": int(frame.n_events.sum()), "median_delta": signed,
                         "ci95_low": lo, "ci95_high": hi, "median_event_absolute_difference": absolute,
                         "abs_ci95_low": alo, "abs_ci95_high": ahi,
                         "unit": "fraction" if metric == "P_share" else "model steps",
                         "inference": "conditional on fixed checkpoints; not equivalence"})
    return pd.DataFrame(rows)


def read_cached_event(path, config_hash, event_id):
    with np.load(path, allow_pickle=False) as payload:
        row = json.loads(str(payload["row_json"].item()))
        if str(payload["config_hash"].item()) != config_hash or row["event_id"] != event_id:
            raise ValueError(f"Cached event fingerprint/ID mismatch: {path}")
        values = payload["attribution_mm_day"]
        if values.shape != (2, 180, 2) or payload["input_date_days"].shape != (180,):
            raise ValueError(f"Cached array shape mismatch: {path}")
    return row
