#!/usr/bin/env python
"""Screen merged mixed-response floods for snow involvement using Caravan SWE.

This is an event-counting screen, not a causal analysis. It reads only events
labelled ``mixed`` in the merged k=3 assignments and classifies each eligible
event as snowmelt dominated, rain-on-snow mixed, snow present but not dominant,
or having no clear snow influence.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


DATE_COLUMN = "date"
SWE_COLUMN = "snow_depth_water_equivalent_mean"
TEMPERATURE_COLUMN = "temperature_2m_mean"
PRECIPITATION_COLUMN = "total_precipitation_sum"
WINDOWS = (7, 15, 30)
PRIMARY_WINDOW = 15
EXPECTED_MIXED_EVENTS = 13353
EXPECTED_MIXED_BASINS = 370

CATEGORY_ORDER = (
    "snowmelt_dominated",
    "rain_on_snow_mixed",
    "snow_present_not_dominant",
    "no_clear_snow_influence",
    "insufficient_data",
)
CATEGORY_LABELS = {
    "snowmelt_dominated": "SWE-dominated",
    "rain_on_snow_mixed": "Rain-on-snow mixed",
    "snow_present_not_dominant": "Snow present, not dominant",
    "no_clear_snow_influence": "No clear SWE influence",
    "insufficient_data": "Insufficient data",
}
SENSITIVITY_RULES = {
    "lenient": {
        "swe_threshold_mm": 5.0,
        "melt_threshold_mm": 2.0,
        "dominant_fraction": 0.40,
        "mixed_fraction": 0.15,
    },
    "primary": {
        "swe_threshold_mm": 10.0,
        "melt_threshold_mm": 5.0,
        "dominant_fraction": 0.50,
        "mixed_fraction": 0.20,
    },
    "strict": {
        "swe_threshold_mm": 20.0,
        "melt_threshold_mm": 10.0,
        "dominant_fraction": 0.60,
        "mixed_fraction": 0.30,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caravan-dir", type=Path, required=True)
    parser.add_argument(
        "--assignments",
        type=Path,
        default=Path(
            "outputs/merged_k3_event_assignments.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/swe"),
    )
    parser.add_argument("--minimum-coverage", type=float, default=0.90)
    parser.add_argument("--snow-temperature", type=float, default=-1.0)
    parser.add_argument("--rain-temperature", type=float, default=1.0)
    parser.add_argument("--melt-temperature", type=float, default=0.0)
    parser.add_argument("--rain-on-snow-min-rain-mm", type=float, default=10.0)
    parser.add_argument(
        "--limit-basins",
        type=int,
        default=None,
        help="Smoke test only: process the first N mixed-event basins.",
    )
    return parser.parse_args()


def liquid_precipitation_fraction(
    temperature: np.ndarray, snow_temperature: float, rain_temperature: float
) -> np.ndarray:
    if rain_temperature <= snow_temperature:
        raise ValueError("rain_temperature must exceed snow_temperature")
    return np.clip(
        (temperature - snow_temperature) / (rain_temperature - snow_temperature),
        0.0,
        1.0,
    )


def finite_or_nan(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return np.where(np.isfinite(values), values, np.nan)


def safe_nanmax(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.max(finite)) if len(finite) else np.nan


def first_finite(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite[0]) if len(finite) else np.nan


def last_finite(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite[-1]) if len(finite) else np.nan


def window_metrics(
    daily: pd.DataFrame,
    peak_date: pd.Timestamp,
    window_days: int,
    snow_temperature: float,
    rain_temperature: float,
    melt_temperature: float,
) -> dict[str, float]:
    dates = pd.date_range(
        peak_date - pd.Timedelta(days=window_days - 1), peak_date, freq="D"
    )
    window = daily.reindex(dates)
    swe = finite_or_nan(window[SWE_COLUMN].to_numpy())
    temperature = finite_or_nan(window[TEMPERATURE_COLUMN].to_numpy())
    precipitation = finite_or_nan(window[PRECIPITATION_COLUMN].to_numpy())

    complete = np.isfinite(swe) & np.isfinite(temperature) & np.isfinite(precipitation)
    valid_pairs = np.isfinite(swe[:-1]) & np.isfinite(swe[1:])
    swe_loss = np.where(valid_pairs, np.maximum(swe[:-1] - swe[1:], 0.0), 0.0)
    warm_pair = valid_pairs & np.isfinite(temperature[1:]) & (
        temperature[1:] > melt_temperature
    )
    warm_swe_loss = float(np.where(warm_pair, swe_loss, 0.0).sum())

    liquid_fraction = liquid_precipitation_fraction(
        temperature, snow_temperature, rain_temperature
    )
    liquid_precipitation = float(
        np.nansum(
            np.where(np.isfinite(precipitation), precipitation, 0.0)
            * liquid_fraction
        )
    )
    denominator = warm_swe_loss + liquid_precipitation
    initial_swe = first_finite(swe)
    final_swe = last_finite(swe)
    return {
        "coverage": float(complete.mean()),
        "valid_swe_pairs": int(valid_pairs.sum()),
        "pre_event_swe_max_mm": safe_nanmax(swe[:-1]),
        "swe_at_window_start_mm": initial_swe,
        "swe_at_peak_mm": final_swe,
        "swe_loss_positive_mm": float(swe_loss.sum()),
        "swe_loss_warm_mm": warm_swe_loss,
        "swe_loss_net_mm": (
            max(initial_swe - final_swe, 0.0)
            if np.isfinite(initial_swe) and np.isfinite(final_swe)
            else np.nan
        ),
        "precipitation_total_mm": float(np.nansum(precipitation)),
        "liquid_precipitation_proxy_mm": liquid_precipitation,
        "melt_fraction_proxy": (
            warm_swe_loss / denominator if denominator > 0 else 0.0
        ),
        "positive_degree_days_c": float(
            np.nansum(np.maximum(temperature, 0.0))
        ),
        "warm_day_count": int(np.sum(np.isfinite(temperature) & (temperature > 0))),
    }


def classify_events(
    frame: pd.DataFrame,
    minimum_coverage: float,
    rain_on_snow_min_rain_mm: float,
    swe_threshold_mm: float,
    melt_threshold_mm: float,
    dominant_fraction: float,
    mixed_fraction: float,
    suffix: str = "15d",
) -> pd.DataFrame:
    required = [
        f"coverage_{suffix}",
        f"valid_swe_pairs_{suffix}",
        f"pre_event_swe_max_mm_{suffix}",
        f"swe_loss_warm_mm_{suffix}",
        f"liquid_precipitation_proxy_mm_{suffix}",
        f"melt_fraction_proxy_{suffix}",
    ]
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"Missing classification columns: {missing}")

    eligible = (
        (frame[f"coverage_{suffix}"] >= minimum_coverage)
        & (frame[f"valid_swe_pairs_{suffix}"] >= window_pair_minimum(suffix))
        & frame[required[2:]].notna().all(axis=1)
    )
    has_snow = frame[f"pre_event_swe_max_mm_{suffix}"] >= swe_threshold_mm
    active_melt = frame[f"swe_loss_warm_mm_{suffix}"] >= melt_threshold_mm
    melt_fraction = frame[f"melt_fraction_proxy_{suffix}"]
    liquid_rain = frame[f"liquid_precipitation_proxy_mm_{suffix}"]

    snowmelt = eligible & has_snow & active_melt & (
        melt_fraction >= dominant_fraction
    )
    rain_on_snow = (
        eligible
        & has_snow
        & active_melt
        & ~snowmelt
        & (liquid_rain >= rain_on_snow_min_rain_mm)
        & (melt_fraction >= mixed_fraction)
    )
    snow_present = eligible & has_snow & ~snowmelt & ~rain_on_snow
    no_snow = eligible & ~has_snow

    category = np.full(len(frame), "insufficient_data", dtype=object)
    category[snowmelt.to_numpy()] = "snowmelt_dominated"
    category[rain_on_snow.to_numpy()] = "rain_on_snow_mixed"
    category[snow_present.to_numpy()] = "snow_present_not_dominant"
    category[no_snow.to_numpy()] = "no_clear_snow_influence"
    return pd.DataFrame(
        {
            "eligible": eligible.astype(int),
            "swe_screen_category": category,
            "swe_dominated_flag": snowmelt.astype(int),
            "rain_on_snow_flag": rain_on_snow.astype(int),
            "clear_snow_involvement_flag": (snowmelt | rain_on_snow).astype(int),
        },
        index=frame.index,
    )


def window_pair_minimum(suffix: str) -> int:
    days = int(suffix.removesuffix("d"))
    return max(2, int(np.ceil((days - 1) * 0.80)))


def read_basin_csv(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    required = [DATE_COLUMN, SWE_COLUMN, TEMPERATURE_COLUMN, PRECIPITATION_COLUMN]
    frame = pd.read_csv(path, usecols=lambda column: column in required)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} lacks columns: {missing}")
    frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
    if frame[DATE_COLUMN].isna().any():
        raise ValueError(f"{path.name} contains invalid dates")
    if frame[DATE_COLUMN].duplicated().any():
        raise ValueError(f"{path.name} contains duplicate dates")
    for column in (SWE_COLUMN, TEMPERATURE_COLUMN, PRECIPITATION_COLUMN):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame.loc[~np.isfinite(frame[column]), column] = np.nan
    negative_swe = int((frame[SWE_COLUMN] < 0).sum())
    negative_precipitation = int((frame[PRECIPITATION_COLUMN] < 0).sum())
    frame.loc[frame[SWE_COLUMN] < 0, SWE_COLUMN] = np.nan
    frame.loc[frame[PRECIPITATION_COLUMN] < 0, PRECIPITATION_COLUMN] = np.nan
    frame = frame.sort_values(DATE_COLUMN).set_index(DATE_COLUMN)
    qa = {
        "n_rows": int(len(frame)),
        "negative_swe_set_nan": negative_swe,
        "negative_precipitation_set_nan": negative_precipitation,
        "missing_swe": int(frame[SWE_COLUMN].isna().sum()),
        "missing_temperature": int(frame[TEMPERATURE_COLUMN].isna().sum()),
        "missing_precipitation": int(frame[PRECIPITATION_COLUMN].isna().sum()),
    }
    return frame, qa


def basin_file_index(caravan_dir: Path, requested: set[str]) -> dict[str, Path]:
    if not caravan_dir.is_dir():
        raise FileNotFoundError(f"Caravan directory does not exist: {caravan_dir}")
    index: dict[str, Path] = {}
    duplicates: dict[str, list[str]] = {}
    for path in caravan_dir.rglob("*.csv"):
        basin_id = path.stem.removeprefix("camels_").zfill(8)
        if basin_id not in requested:
            continue
        if basin_id in index:
            duplicates.setdefault(basin_id, [str(index[basin_id])]).append(str(path))
        else:
            index[basin_id] = path
    if duplicates:
        raise RuntimeError(f"Duplicate Caravan basin files: {duplicates}")
    missing = sorted(requested - set(index))
    if missing:
        raise FileNotFoundError(
            f"Missing Caravan files for {len(missing)} basins; first IDs: {missing[:10]}"
        )
    return index


def load_mixed_assignments(path: Path, limit_basins: int | None) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"basin_id": str})
    required = {
        "event_id",
        "scenario",
        "cohort",
        "basin_id",
        "peak_date",
        "merged_class",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Assignments missing columns: {missing}")
    frame["basin_id"] = frame["basin_id"].str.zfill(8)
    frame["peak_date"] = pd.to_datetime(frame["peak_date"], errors="raise")
    if frame["event_id"].duplicated().any():
        raise ValueError("Duplicate event_id values in assignments")
    frame = frame.loc[frame["merged_class"] == "mixed"].copy()
    if frame.empty:
        raise ValueError("No merged_class=mixed events were found")
    if limit_basins is not None:
        if limit_basins < 1:
            raise ValueError("limit_basins must be positive")
        keep = sorted(frame["basin_id"].unique())[:limit_basins]
        frame = frame.loc[frame["basin_id"].isin(keep)].copy()
    return frame.sort_values(["basin_id", "peak_date"]).reset_index(drop=True)


def compute_event_metrics(
    assignments: pd.DataFrame,
    files: dict[str, Path],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    records: list[dict[str, object]] = []
    qa_records: list[dict[str, object]] = []
    grouped = list(assignments.groupby("basin_id", sort=True))
    try:
        from tqdm.auto import tqdm

        iterator = tqdm(grouped, desc="Mixed-event SWE screening", unit="basin")
    except ImportError:
        iterator = grouped

    for basin_id, events in iterator:
        daily, qa = read_basin_csv(files[basin_id])
        qa_records.append({"basin_id": basin_id, "path": str(files[basin_id]), **qa})
        for event in events.itertuples(index=False):
            record: dict[str, object] = {
                "event_id": event.event_id,
                "scenario": event.scenario,
                "cohort": event.cohort,
                "basin_id": basin_id,
                "peak_date": pd.Timestamp(event.peak_date).date().isoformat(),
                "merged_class": "mixed",
            }
            for days in WINDOWS:
                metrics = window_metrics(
                    daily,
                    pd.Timestamp(event.peak_date),
                    days,
                    args.snow_temperature,
                    args.rain_temperature,
                    args.melt_temperature,
                )
                for name, value in metrics.items():
                    record[f"{name}_{days}d"] = value
            records.append(record)
    diagnostics = pd.DataFrame(records)
    labels = classify_events(
        diagnostics,
        args.minimum_coverage,
        args.rain_on_snow_min_rain_mm,
        **SENSITIVITY_RULES["primary"],
    )
    return pd.concat([diagnostics, labels], axis=1), pd.DataFrame(qa_records)


def category_summary(events: pd.DataFrame) -> pd.DataFrame:
    total = len(events)
    eligible_total = int(events["eligible"].sum())
    rows = []
    for category in CATEGORY_ORDER:
        count = int((events["swe_screen_category"] == category).sum())
        rows.append(
            {
                "category": category,
                "category_label": CATEGORY_LABELS[category],
                "n_events": count,
                "percent_of_all_mixed_events": count / total * 100,
                "percent_of_eligible_events": (
                    count / eligible_total * 100
                    if category != "insufficient_data" and eligible_total
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def headline_summary(events: pd.DataFrame) -> pd.DataFrame:
    total = len(events)
    eligible = events.loc[events["eligible"] == 1]
    eligible_n = len(eligible)
    categories = eligible["swe_screen_category"]
    rows = [
        (
            "strict_swe_dominated",
            int((categories == "snowmelt_dominated").sum()),
            "Primary-rule snowmelt-dominated category only",
        ),
        (
            "clear_snow_involvement",
            int(categories.isin(["snowmelt_dominated", "rain_on_snow_mixed"]).sum()),
            "Snowmelt-dominated plus rain-on-snow mixed",
        ),
        (
            "other_or_not_dominant",
            int(
                categories.isin(
                    ["snow_present_not_dominant", "no_clear_snow_influence"]
                ).sum()
            ),
            "Eligible events without clear dominant snow involvement",
        ),
        (
            "insufficient_data",
            total - eligible_n,
            "Events failing the primary coverage rule",
        ),
    ]
    return pd.DataFrame(
        [
            {
                "headline_metric": name,
                "n_events": count,
                "percent_of_all_mixed_events": count / total * 100,
                "percent_of_eligible_events": (
                    count / eligible_n * 100
                    if name != "insufficient_data" and eligible_n
                    else np.nan
                ),
                "definition": definition,
            }
            for name, count, definition in rows
        ]
    )


def sensitivity_summary(events: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    identity = events[["event_id"]]
    for rule_name, rule in SENSITIVITY_RULES.items():
        labels = classify_events(
            events,
            args.minimum_coverage,
            args.rain_on_snow_min_rain_mm,
            **rule,
        )
        classified = pd.concat([identity, labels], axis=1)
        eligible = classified.loc[classified["eligible"] == 1]
        for category in CATEGORY_ORDER[:-1]:
            count = int((eligible["swe_screen_category"] == category).sum())
            rows.append(
                {
                    "rule": rule_name,
                    **rule,
                    "rain_on_snow_min_liquid_precip_mm": args.rain_on_snow_min_rain_mm,
                    "n_eligible_events": int(len(eligible)),
                    "category": category,
                    "n_events": count,
                    "percent_of_eligible_events": (
                        count / len(eligible) * 100 if len(eligible) else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def validate_args(args: argparse.Namespace) -> None:
    if not 0 < args.minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be in (0, 1]")
    if args.rain_on_snow_min_rain_mm < 0:
        raise ValueError("rain_on_snow_min_rain_mm must be non-negative")
    if args.rain_temperature <= args.snow_temperature:
        raise ValueError("rain_temperature must exceed snow_temperature")


def main() -> int:
    args = parse_args()
    validate_args(args)
    assignments = load_mixed_assignments(args.assignments, args.limit_basins)
    if args.limit_basins is None:
        if len(assignments) != EXPECTED_MIXED_EVENTS:
            raise ValueError(
                f"Expected {EXPECTED_MIXED_EVENTS:,} mixed events, found {len(assignments):,}"
            )
        if assignments["basin_id"].nunique() != EXPECTED_MIXED_BASINS:
            raise ValueError(
                f"Expected {EXPECTED_MIXED_BASINS} mixed-event basins, found "
                f"{assignments['basin_id'].nunique()}"
            )
    files = basin_file_index(args.caravan_dir, set(assignments["basin_id"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    events, basin_qa = compute_event_metrics(assignments, files, args)
    categories = category_summary(events)
    headline = headline_summary(events)
    sensitivity = sensitivity_summary(events, args)

    events.to_csv(args.output_dir / "mixed_events_swe_screening.csv", index=False)
    categories.to_csv(args.output_dir / "mixed_swe_primary_categories.csv", index=False)
    headline.to_csv(args.output_dir / "mixed_swe_headline_counts.csv", index=False)
    sensitivity.to_csv(args.output_dir / "mixed_swe_threshold_sensitivity.csv", index=False)
    basin_qa.to_csv(args.output_dir / "basin_input_qa.csv", index=False)

    metadata = {
        "purpose": "event counting screen; no causal inference",
        "n_mixed_events": int(len(events)),
        "n_basins": int(events["basin_id"].nunique()),
        "n_eligible_events": int(events["eligible"].sum()),
        "windows_days": list(WINDOWS),
        "primary_window_days": PRIMARY_WINDOW,
        "minimum_coverage": args.minimum_coverage,
        "temperature_partition_c": {
            "all_snow_at_or_below": args.snow_temperature,
            "all_rain_at_or_above": args.rain_temperature,
            "melt_day_above": args.melt_temperature,
        },
        "primary_thresholds": SENSITIVITY_RULES["primary"],
        "sensitivity_thresholds": SENSITIVITY_RULES,
        "rain_on_snow_min_liquid_precipitation_mm": args.rain_on_snow_min_rain_mm,
        "interpretation_guardrail": (
            "SWE loss is an ERA5-Land proxy and may include processes other than runoff-producing "
            "melt. Categories quantify evidence for snow involvement, not proven causality."
        ),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "smoke_limit_basins": args.limit_basins,
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nPrimary category counts")
    print(categories.to_string(index=False))
    print("\nHeadline counts")
    print(headline.to_string(index=False))
    print(f"\nOutputs: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

