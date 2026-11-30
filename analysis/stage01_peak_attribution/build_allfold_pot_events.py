#!/usr/bin/env python3
"""Build matched observed-Q95 flood-event files for all requested folds."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--scalers-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--scenarios", nargs="+", default=["early_to_late", "late_to_early"]
    )
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--separation-days", type=int, default=15)
    parser.add_argument(
        "--regional-only",
        action="store_true",
        help="Build events from Regional predictions without requiring Local outputs.",
    )
    return parser.parse_args()


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=path.parent)
    os.close(handle)
    temporary = Path(name)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=path.parent)
    os.close(handle)
    temporary = Path(name)
    try:
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_predictions(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, dtype={"basin_id": str})
    required = {"basin_id", "date", "Q_observed_mm_day"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    frame["basin_id"] = frame["basin_id"].str.zfill(8)
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["Q_observed_mm_day"] = pd.to_numeric(
        frame["Q_observed_mm_day"], errors="coerce"
    )
    if frame.duplicated(["basin_id", "date"]).any():
        raise ValueError(f"{path}: duplicate basin/date rows")
    return frame.sort_values(["basin_id", "date"]).reset_index(drop=True)


def unseen_basins(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    basins = [str(value).zfill(8) for value in payload["unseen_basins"]]
    if len(basins) != len(set(basins)):
        raise ValueError(f"{path}: duplicate unseen basin IDs")
    return basins


def pot_events(
    q: np.ndarray, dates: np.ndarray, threshold: float, separation_days: int
) -> list[dict]:
    """Match the established evaluator: Q95 runs, then >=15-day peak declustering."""
    q = np.asarray(q, dtype=float)
    dates = np.asarray(dates, dtype="datetime64[D]")
    candidates: list[dict] = []
    i = 0
    while i < len(q):
        if not np.isfinite(q[i]) or q[i] <= threshold:
            i += 1
            continue
        start = i
        i += 1
        # A missing calendar day ends an exceedance run.
        while (
            i < len(q)
            and np.isfinite(q[i])
            and q[i] > threshold
            and int((dates[i] - dates[i - 1]).astype(int)) == 1
        ):
            i += 1
        end = i - 1
        peak = start + int(np.argmax(q[start:i]))
        candidates.append(
            {
                "start_date": str(dates[start]),
                "end_date": str(dates[end]),
                "peak_date": str(dates[peak]),
                "observed_peak_mm_day": float(q[peak]),
                "duration_days": int((dates[end] - dates[start]).astype(int)) + 1,
                "observed_event_volume_mm": float(np.nansum(q[start:i])),
                "threshold_mm_day": float(threshold),
            }
        )

    selected: list[dict] = []
    # Consider larger peaks first when applying the minimum separation.
    for event in sorted(candidates, key=lambda row: (-row["observed_peak_mm_day"], row["peak_date"])):
        day = np.datetime64(event["peak_date"])
        if all(
            abs(int((day - np.datetime64(other["peak_date"])).astype(int)))
            >= separation_days
            for other in selected
        ):
            selected.append(event)
    return sorted(selected, key=lambda row: row["peak_date"])


def validate_local_against_regional(
    scenario: str, basin: str, regional: pd.DataFrame, local: pd.DataFrame
) -> None:
    regional = regional.loc[regional["basin_id"] == basin, ["date", "Q_observed_mm_day"]]
    local = local.loc[local["basin_id"] == basin, ["date", "Q_observed_mm_day"]]
    if not regional["date"].reset_index(drop=True).equals(local["date"].reset_index(drop=True)):
        raise ValueError(f"{scenario}/{basin}: Regional and Local Test dates differ")
    if not np.allclose(
        regional["Q_observed_mm_day"].to_numpy(float),
        local["Q_observed_mm_day"].to_numpy(float),
        rtol=0,
        atol=1e-10,
        equal_nan=True,
    ):
        raise ValueError(f"{scenario}/{basin}: Regional and Local observed Q differ")


def main() -> int:
    args = parse_args()
    if not 0 < args.percentile < 100:
        raise ValueError("--percentile must be between 0 and 100")
    if args.separation_days <= 0:
        raise ValueError("--separation-days must be positive")
    if any(fold < 1 or fold > 10 for fold in args.folds):
        raise ValueError("--folds values must be in 1..10")

    all_events: list[pd.DataFrame] = []
    count_rows: list[dict] = []
    for scenario in args.scenarios:
        scenario_events: list[pd.DataFrame] = []
        for fold in args.folds:
            scaler_path = args.scalers_dir / scenario / f"scaler_fold_{fold:02d}.json"
            expected_basins = unseen_basins(scaler_path)
            regional_path = (
                args.runs_dir / scenario / "regional" / f"fold_{fold:02d}" / "test_predictions.csv"
            )
            regional = read_predictions(regional_path)
            actual_basins = sorted(regional["basin_id"].unique())
            if actual_basins != sorted(expected_basins):
                missing = sorted(set(expected_basins) - set(actual_basins))
                extra = sorted(set(actual_basins) - set(expected_basins))
                raise ValueError(
                    f"{scenario}/fold_{fold:02d}: Regional Test basin mismatch; "
                    f"missing={missing[:10]}, extra={extra[:10]}"
                )

            rows: list[dict] = []
            for basin in expected_basins:
                if not args.regional_only:
                    local_path = args.runs_dir / scenario / "local" / basin / "test_predictions.csv"
                    local = read_predictions(local_path)
                    if sorted(local["basin_id"].unique()) != [basin]:
                        raise ValueError(f"{local_path}: expected basin {basin}")
                    validate_local_against_regional(scenario, basin, regional, local)

                basin_data = regional.loc[regional["basin_id"] == basin].copy()
                observed = basin_data["Q_observed_mm_day"].to_numpy(float)
                finite = np.isfinite(observed)
                if not finite.any():
                    raise ValueError(f"{scenario}/{basin}: no finite Test observations")
                threshold = float(np.percentile(observed[finite], args.percentile))
                events = pot_events(
                    observed,
                    basin_data["date"].to_numpy(dtype="datetime64[D]"),
                    threshold,
                    args.separation_days,
                )
                if not events:
                    raise ValueError(f"{scenario}/{basin}: no POT events")
                for event_index, event in enumerate(events, start=1):
                    rows.append(
                        {
                            "scenario": scenario,
                            "fold": fold,
                            "basin_id": basin,
                            "event_id": f"{scenario}|{basin}|{event['peak_date']}",
                            "event_index_within_basin": event_index,
                            "threshold_percentile": args.percentile,
                            "minimum_peak_separation_days": args.separation_days,
                            **event,
                        }
                    )

            fold_events = pd.DataFrame(rows).sort_values(["basin_id", "peak_date"])
            fold_path = args.output_dir / scenario / f"fold_{fold:02d}_events.csv"
            atomic_csv(fold_path, fold_events)
            scenario_events.append(fold_events)
            count_rows.append(
                {
                    "scenario": scenario,
                    "fold": fold,
                    "n_basins": len(expected_basins),
                    "n_events": len(fold_events),
                    "events_file": str(fold_path.resolve()),
                }
            )
            print(f"[EVENTS] {scenario} fold {fold:02d}: {len(expected_basins)} basins, {len(fold_events)} events")

        combined_scenario = pd.concat(scenario_events, ignore_index=True)
        atomic_csv(args.output_dir / f"{scenario}_all_folds_events.csv", combined_scenario)
        all_events.append(combined_scenario)

    counts = pd.DataFrame(count_rows).sort_values(["scenario", "fold"])
    atomic_csv(args.output_dir / "event_counts.csv", counts)
    atomic_csv(args.output_dir / "all_scenarios_all_folds_events.csv", pd.concat(all_events, ignore_index=True))
    atomic_json(
        args.output_dir / "event_definition.json",
        {
            "threshold": f"within-basin observed Test Q {args.percentile:g}th percentile",
            "threshold_operator": "Q > percentile threshold",
            "minimum_peak_separation_calendar_days": args.separation_days,
            "missing_date_rule": "calendar gaps split exceedance runs",
            "scenarios": args.scenarios,
            "folds": args.folds,
            "regional_only": args.regional_only,
            "n_basins_total_per_scenario": counts.groupby("scenario")["n_basins"].sum().astype(int).to_dict(),
            "n_events_total_per_scenario": counts.groupby("scenario")["n_events"].sum().astype(int).to_dict(),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
