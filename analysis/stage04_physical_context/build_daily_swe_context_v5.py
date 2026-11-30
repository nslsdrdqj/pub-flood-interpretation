#!/usr/bin/env python
"""Replace C1's melt proxy with raw daily SWE, reusing saved P/T attribution.

Run on the Caravan data computer after the original stage-26 extraction.
The old outputs are read but never modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from plot_physical_context import (
    DATE,
    DISPLAY_DAYS,
    SWE,
    caravan_files,
    curve_summary,
)


STAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = STAGE_DIR.parent.parent


def read_daily_swe(path: Path) -> pd.Series:
    frame = pd.read_csv(path, usecols=[DATE, SWE])
    frame[DATE] = pd.to_datetime(frame[DATE], errors="coerce")
    if frame[DATE].isna().any() or frame[DATE].duplicated().any():
        raise ValueError(f"Invalid or duplicate dates in {path}")
    frame[SWE] = pd.to_numeric(frame[SWE], errors="coerce")
    frame.loc[~np.isfinite(frame[SWE]) | frame[SWE].lt(0), SWE] = np.nan
    return frame.set_index(DATE)[SWE].sort_index()


def replace_c1_swe(
    events: pd.DataFrame,
    physical: np.ndarray,
    caravan_dir: Path,
    minimum_coverage: float,
) -> tuple[np.ndarray, dict[str, str]]:
    if not 0 < minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be in (0, 1]")
    updated = physical.copy()
    c1_events = events.loc[events["new_class"] == 1]
    updated[c1_events["array_index"].to_numpy(dtype=int)] = np.nan
    reasons: dict[str, str] = {}
    files = caravan_files(caravan_dir, set(c1_events["basin_id"]))
    for basin_id, basin_events in c1_events.groupby("basin_id", sort=True):
        swe = read_daily_swe(files[basin_id])
        for row in basin_events.itertuples(index=False):
            dates = pd.date_range(end=pd.Timestamp(row.peak_date), periods=DISPLAY_DAYS, freq="D")
            values = swe.reindex(dates).to_numpy(dtype=np.float32)
            coverage = float(np.isfinite(values).mean())
            if coverage >= minimum_coverage:
                updated[int(row.array_index)] = values
            else:
                reasons[str(row.event_id)] = f"daily_swe_coverage_{coverage:.3f}"
    return updated, reasons


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assignments", type=Path,
        default=PROJECT_DIR / "outputs/classified/"
        "process_reclassified_event_assignments.csv",
    )
    parser.add_argument(
        "--old-output-dir", type=Path, default=STAGE_DIR / "outputs",
    )
    parser.add_argument(
        "--caravan-dir", type=Path, required=True,
    )
    parser.add_argument(
        "--output-dir", type=Path, default=STAGE_DIR / "outputs_daily_swe_v5",
    )
    parser.add_argument("--minimum-coverage", type=float, default=.90)
    args = parser.parse_args()

    events = pd.read_csv(args.assignments, dtype={"basin_id": str})
    events["basin_id"] = events["basin_id"].str.zfill(8)
    events = events.sort_values("array_index").reset_index(drop=True)
    if not np.array_equal(events["array_index"].to_numpy(), np.arange(len(events))):
        raise ValueError("Event array_index is not contiguous")

    cache_path = args.old_output_dir / "physical_event_curves_60d.npz"
    with np.load(cache_path, allow_pickle=False) as cached:
        cached_event_ids = cached["event_id"]
        physical = cached["physical"]
        attribution = cached["attribution"]
    if not np.array_equal(events["event_id"].to_numpy(dtype=str), cached_event_ids):
        raise ValueError("Cached curves and event assignments do not match")
    if physical.shape != (len(events), DISPLAY_DAYS):
        raise ValueError(f"Unexpected physical curve shape: {physical.shape}")
    if attribution.shape != (len(events), DISPLAY_DAYS, 2):
        raise ValueError(f"Unexpected attribution curve shape: {attribution.shape}")

    old_c1_count = int(np.isfinite(physical[events["new_class"].to_numpy() == 1]).any(axis=1).sum())
    updated, c1_reasons = replace_c1_swe(
        events, physical, args.caravan_dir, args.minimum_coverage,
    )
    if not np.array_equal(updated[events["new_class"].to_numpy() != 1],
                          physical[events["new_class"].to_numpy() != 1], equal_nan=True):
        raise AssertionError("C2/C3 physical curves changed unexpectedly")
    profiles, counts = curve_summary(events, attribution, updated)
    counts.loc[counts["class"] == 1, "physical_variable"] = "snow_depth_water_equivalent_mean"

    old_excluded = pd.read_csv(args.old_output_dir / "excluded_physical_events.csv")
    old_reasons = dict(zip(old_excluded["event_id"], old_excluded["reason"]))
    excluded_mask = ~np.isfinite(updated).any(axis=1)
    excluded = events.loc[excluded_mask, ["event_id", "basin_id", "new_class"]].copy()
    excluded["reason"] = [
        c1_reasons.get(event_id, old_reasons.get(event_id, "physical_coverage_below_threshold"))
        for event_id in excluded["event_id"]
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    profiles.to_csv(args.output_dir / "physical_attribution_profiles_60d.csv", index=False)
    counts.to_csv(args.output_dir / "paired_event_counts.csv", index=False)
    excluded.to_csv(args.output_dir / "excluded_physical_events.csv", index=False)
    np.savez_compressed(
        args.output_dir / "physical_event_curves_60d.npz",
        event_id=events["event_id"].to_numpy(dtype=str),
        physical=updated,
        attribution=attribution,
    )
    (args.output_dir / "figure_qa.json").write_text(
        json.dumps({
            "n_events": len(events),
            "physical_c1": "raw daily CARAVAN snow_depth_water_equivalent_mean in mm",
            "physical_c2_c3": "unchanged from original stage-26 extraction",
            "attribution": "unchanged saved P/T attribution; no SHAP recomputation",
            "minimum_physical_coverage": args.minimum_coverage,
            "old_c1_included": old_c1_count,
            "new_counts": counts.to_dict(orient="records"),
            "excluded_events": len(excluded),
            "display_days": DISPLAY_DAYS,
        }, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print(counts.to_string(index=False))
    print(f"Output: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
