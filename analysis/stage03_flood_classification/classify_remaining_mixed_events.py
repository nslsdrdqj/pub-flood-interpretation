#!/usr/bin/env python
"""Diagnose non-snow-dominated events remaining in the merged mixed class.

This is a descriptive screening step, not causal attribution. It combines
liquid-precipitation intensity with antecedent ERA5-Land soil-water state,
expressed as within-basin, within-calendar-month percentiles.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd


DATE_COLUMN = "date"
TEMPERATURE_COLUMN = "temperature_2m_mean"
PRECIPITATION_COLUMN = "total_precipitation_sum"
SOIL_COLUMNS = tuple(
    f"volumetric_soil_water_layer_{layer}_mean" for layer in range(1, 5)
)
EXPECTED_EVENTS = 7185
EXPECTED_BASINS = 361

CATEGORY_ORDER = (
    "rainfall_on_wet_soil_signal",
    "strong_rainfall_signal",
    "antecedent_wetness_signal",
    "moderate_rainfall_signal",
    "weak_snow_background",
    "unresolved_low_signal",
    "insufficient_data",
)
CATEGORY_LABELS = {
    "rainfall_on_wet_soil_signal": "Rainfall on wet soil",
    "strong_rainfall_signal": "Strong rainfall",
    "antecedent_wetness_signal": "Antecedent wetness",
    "moderate_rainfall_signal": "Moderate rainfall",
    "weak_snow_background": "Weak snow background",
    "unresolved_low_signal": "Unresolved / low signal",
    "insufficient_data": "Insufficient data",
}
SENSITIVITY_RULES = {
    "lenient": {
        "high_rain_percentile": 0.85,
        "wet_soil_percentile": 0.75,
        "moderate_rain_percentile": 0.65,
    },
    "primary": {
        "high_rain_percentile": 0.90,
        "wet_soil_percentile": 0.80,
        "moderate_rain_percentile": 0.75,
    },
    "strict": {
        "high_rain_percentile": 0.95,
        "wet_soil_percentile": 0.90,
        "moderate_rain_percentile": 0.85,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caravan-dir", type=Path, required=True)
    parser.add_argument(
        "--swe-events",
        type=Path,
        default=Path(
            "outputs/swe/"
            "mixed_events_swe_screening.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/mixed"),
    )
    parser.add_argument("--minimum-coverage", type=float, default=0.90)
    parser.add_argument("--snow-temperature", type=float, default=-1.0)
    parser.add_argument("--rain-temperature", type=float, default=1.0)
    parser.add_argument(
        "--limit-basins",
        type=int,
        default=None,
        help="Smoke test only: process the first N remaining-event basins.",
    )
    return parser.parse_args()


def liquid_precipitation_fraction(
    temperature: pd.Series, snow_temperature: float, rain_temperature: float
) -> pd.Series:
    if rain_temperature <= snow_temperature:
        raise ValueError("rain_temperature must exceed snow_temperature")
    values = np.clip(
        (temperature.to_numpy(dtype=float) - snow_temperature)
        / (rain_temperature - snow_temperature),
        0.0,
        1.0,
    )
    return pd.Series(values, index=temperature.index, dtype=float)


def root_zone_soil_water(frame: pd.DataFrame) -> pd.Series:
    """Depth-weight layers 1-3 over the upper 1 m (7, 21 and 72 cm)."""
    weights = np.array([0.07, 0.21, 0.72], dtype=float)
    values = frame.loc[:, SOIL_COLUMNS[:3]].to_numpy(dtype=float)
    complete = np.isfinite(values).all(axis=1)
    result = np.full(len(frame), np.nan, dtype=float)
    result[complete] = values[complete] @ weights
    return pd.Series(result, index=frame.index, dtype=float)


def monthly_percentile(series: pd.Series) -> pd.Series:
    """Empirical percentile within one basin and calendar month."""
    return series.groupby(series.index.month).rank(method="average", pct=True)


def rolling_with_coverage(
    series: pd.Series, days: int, minimum_coverage: float, shift_days: int = 0
) -> tuple[pd.Series, pd.Series]:
    minimum = int(np.ceil(days * minimum_coverage))
    values = series.rolling(days, min_periods=minimum).mean()
    coverage = series.notna().astype(float).rolling(days, min_periods=1).mean()
    if shift_days:
        values = values.shift(shift_days)
        coverage = coverage.shift(shift_days)
    return values, coverage


def rolling_sum_with_coverage(
    series: pd.Series, days: int, minimum_coverage: float
) -> tuple[pd.Series, pd.Series]:
    minimum = int(np.ceil(days * minimum_coverage))
    values = series.rolling(days, min_periods=minimum).sum()
    coverage = series.notna().astype(float).rolling(days, min_periods=1).mean()
    return values, coverage


def prepare_daily_features(
    daily: pd.DataFrame,
    minimum_coverage: float,
    snow_temperature: float,
    rain_temperature: float,
) -> pd.DataFrame:
    features = pd.DataFrame(index=daily.index)
    liquid_fraction = liquid_precipitation_fraction(
        daily[TEMPERATURE_COLUMN], snow_temperature, rain_temperature
    )
    liquid_precipitation = daily[PRECIPITATION_COLUMN] * liquid_fraction
    root_zone = root_zone_soil_water(daily)

    for days in (3, 7, 15):
        total, coverage = rolling_sum_with_coverage(
            liquid_precipitation, days, minimum_coverage
        )
        features[f"liquid_precipitation_mm_{days}d"] = total
        features[f"precipitation_coverage_{days}d"] = coverage
        features[f"liquid_precipitation_percentile_{days}d"] = monthly_percentile(
            total
        )

    soil_series = {
        "surface": daily[SOIL_COLUMNS[0]],
        "root_zone": root_zone,
        "deep": daily[SOIL_COLUMNS[3]],
    }
    for name, series in soil_series.items():
        for days in (7, 15):
            mean, coverage = rolling_with_coverage(
                series, days, minimum_coverage, shift_days=1
            )
            features[f"antecedent_{name}_soil_water_{days}d"] = mean
            features[f"antecedent_{name}_coverage_{days}d"] = coverage
            features[f"antecedent_{name}_percentile_{days}d"] = monthly_percentile(
                mean
            )

    for layer, column in enumerate(SOIL_COLUMNS, start=1):
        mean, _ = rolling_with_coverage(
            daily[column], 7, minimum_coverage, shift_days=1
        )
        features[f"antecedent_soil_layer_{layer}_mean_7d"] = mean

    features["trigger_rain_percentile"] = features[
        [
            "liquid_precipitation_percentile_3d",
            "liquid_precipitation_percentile_7d",
        ]
    ].max(axis=1, skipna=False)
    features["antecedent_wetness_percentile"] = features[
        [
            "antecedent_surface_percentile_7d",
            "antecedent_root_zone_percentile_7d",
        ]
    ].max(axis=1, skipna=False)
    return features


def read_basin_csv(
    path: Path,
) -> tuple[pd.DataFrame, dict[str, int]]:
    required = [DATE_COLUMN, TEMPERATURE_COLUMN, PRECIPITATION_COLUMN, *SOIL_COLUMNS[:3]]
    columns = [*required, SOIL_COLUMNS[3]]
    frame = pd.read_csv(path, usecols=lambda column: column in columns)
    # Deep soil water is a diagnostic only. Keep its output columns when absent.
    if SOIL_COLUMNS[3] not in frame:
        frame[SOIL_COLUMNS[3]] = np.nan
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} lacks columns: {missing}")
    frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
    if frame[DATE_COLUMN].isna().any():
        raise ValueError(f"{path.name} contains invalid dates")
    if frame[DATE_COLUMN].duplicated().any():
        raise ValueError(f"{path.name} contains duplicate dates")
    for column in columns[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame.loc[~np.isfinite(frame[column]), column] = np.nan
    negative_precipitation = int((frame[PRECIPITATION_COLUMN] < 0).sum())
    frame.loc[frame[PRECIPITATION_COLUMN] < 0, PRECIPITATION_COLUMN] = np.nan
    invalid_soil = int(
        sum(((frame[column] < 0) | (frame[column] > 1)).sum() for column in SOIL_COLUMNS)
    )
    for column in SOIL_COLUMNS:
        frame.loc[(frame[column] < 0) | (frame[column] > 1), column] = np.nan
    frame = frame.sort_values(DATE_COLUMN).set_index(DATE_COLUMN)
    qa = {
        "n_rows": int(len(frame)),
        "negative_precipitation_set_nan": negative_precipitation,
        "invalid_soil_values_set_nan": invalid_soil,
        "missing_temperature": int(frame[TEMPERATURE_COLUMN].isna().sum()),
        "missing_precipitation": int(frame[PRECIPITATION_COLUMN].isna().sum()),
        **{
            f"missing_soil_layer_{layer}": int(frame[column].isna().sum())
            for layer, column in enumerate(SOIL_COLUMNS, start=1)
        },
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


def load_remaining_events(path: Path, limit_basins: int | None) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"basin_id": str})
    required = {
        "event_id",
        "scenario",
        "cohort",
        "basin_id",
        "peak_date",
        "eligible",
        "swe_screen_category",
        "clear_snow_involvement_flag",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"SWE event file missing columns: {missing}")
    frame["basin_id"] = frame["basin_id"].str.zfill(8)
    frame["peak_date"] = pd.to_datetime(frame["peak_date"], errors="raise")
    frame = frame.loc[
        (frame["eligible"] == 1)
        & (frame["clear_snow_involvement_flag"] == 0)
        & frame["swe_screen_category"].isin(
            ["snow_present_not_dominant", "no_clear_snow_influence"]
        )
    ].copy()
    if frame["event_id"].duplicated().any():
        raise ValueError("Duplicate event_id values in remaining events")
    if limit_basins is not None:
        if limit_basins < 1:
            raise ValueError("limit_basins must be positive")
        keep = sorted(frame["basin_id"].unique())[:limit_basins]
        frame = frame.loc[frame["basin_id"].isin(keep)].copy()
    if frame.empty:
        raise ValueError("No eligible non-clear-snow events were found")
    return frame.sort_values(["basin_id", "peak_date"]).reset_index(drop=True)


def compute_event_features(
    events: pd.DataFrame,
    files: dict[str, Path],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    records: list[pd.DataFrame] = []
    qa_records: list[dict[str, object]] = []
    grouped = list(events.groupby("basin_id", sort=True))
    try:
        from tqdm.auto import tqdm

        iterator = tqdm(grouped, desc="Remaining mixed-event diagnostics", unit="basin")
    except ImportError:
        iterator = grouped

    for basin_id, basin_events in iterator:
        daily, qa = read_basin_csv(files[basin_id])
        features = prepare_daily_features(
            daily,
            args.minimum_coverage,
            args.snow_temperature,
            args.rain_temperature,
        )
        selected = features.reindex(basin_events["peak_date"]).reset_index(drop=True)
        identity = basin_events.reset_index(drop=True).copy()
        records.append(pd.concat([identity, selected], axis=1))
        qa_records.append({"basin_id": basin_id, "path": str(files[basin_id]), **qa})
    return pd.concat(records, ignore_index=True), pd.DataFrame(qa_records)


def classify_events(
    frame: pd.DataFrame,
    high_rain_percentile: float,
    wet_soil_percentile: float,
    moderate_rain_percentile: float,
) -> pd.DataFrame:
    rain = frame["trigger_rain_percentile"]
    wetness = frame["antecedent_wetness_percentile"]
    required = frame[
        [
            "precipitation_coverage_3d",
            "precipitation_coverage_7d",
            "antecedent_surface_coverage_7d",
            "antecedent_root_zone_coverage_7d",
            "trigger_rain_percentile",
            "antecedent_wetness_percentile",
        ]
    ]
    eligible = required.notna().all(axis=1)
    wet = eligible & (wetness >= wet_soil_percentile)
    strong_rain = eligible & (rain >= high_rain_percentile)
    moderate_rain = eligible & (rain >= moderate_rain_percentile)
    # Preserve rain on wet soil as a separate diagnostic for the final assignment.
    compound = wet & moderate_rain
    strong_only = strong_rain & ~compound
    wet_only = wet & ~moderate_rain
    moderate_only = moderate_rain & ~strong_rain & ~compound
    weak_snow = (
        eligible
        & ~(compound | strong_only | wet_only | moderate_only)
        & (frame["swe_screen_category"] == "snow_present_not_dominant")
    )
    unresolved = eligible & ~(
        compound | strong_only | wet_only | moderate_only | weak_snow
    )

    category = np.full(len(frame), "insufficient_data", dtype=object)
    category[compound.to_numpy()] = "rainfall_on_wet_soil_signal"
    category[strong_only.to_numpy()] = "strong_rainfall_signal"
    category[wet_only.to_numpy()] = "antecedent_wetness_signal"
    category[moderate_only.to_numpy()] = "moderate_rainfall_signal"
    category[weak_snow.to_numpy()] = "weak_snow_background"
    category[unresolved.to_numpy()] = "unresolved_low_signal"
    return pd.DataFrame(
        {
            "diagnostic_eligible": eligible.astype(int),
            "remaining_mechanism_category": category,
            "high_rain_flag": strong_rain.astype(int),
            "wet_antecedent_flag": wet.astype(int),
            "moderate_rain_flag": moderate_rain.astype(int),
        },
        index=frame.index,
    )


def category_summary(events: pd.DataFrame) -> pd.DataFrame:
    total = len(events)
    eligible_n = int(events["diagnostic_eligible"].sum())
    rows = []
    for category in CATEGORY_ORDER:
        count = int((events["remaining_mechanism_category"] == category).sum())
        rows.append(
            {
                "category": category,
                "category_label": CATEGORY_LABELS[category],
                "n_events": count,
                "percent_of_remaining_events": count / total * 100,
                "percent_of_diagnostic_eligible_events": (
                    count / eligible_n * 100
                    if category != "insufficient_data" and eligible_n
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def grouped_summary(events: pd.DataFrame, grouping: str) -> pd.DataFrame:
    counts = (
        events.groupby([grouping, "remaining_mechanism_category"], observed=True)
        .size()
        .rename("n_events")
        .reset_index()
    )
    totals = events.groupby(grouping).size().rename("group_total")
    counts = counts.join(totals, on=grouping)
    counts["percent_within_group"] = counts["n_events"] / counts["group_total"] * 100
    return counts


def sensitivity_summary(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rule_name, rule in SENSITIVITY_RULES.items():
        labels = classify_events(events, **rule)
        for category in CATEGORY_ORDER:
            count = int((labels["remaining_mechanism_category"] == category).sum())
            rows.append(
                {
                    "rule": rule_name,
                    **rule,
                    "category": category,
                    "n_events": count,
                    "percent_of_remaining_events": count / len(labels) * 100,
                }
            )
    return pd.DataFrame(rows)


def headline_summary(events: pd.DataFrame) -> pd.DataFrame:
    categories = events["remaining_mechanism_category"]
    total = len(events)
    rows = [
        (
            "rainfall_signal",
            categories.isin(
                [
                    "rainfall_on_wet_soil_signal",
                    "strong_rainfall_signal",
                    "moderate_rainfall_signal",
                ]
            ),
            "Moderate/strong rainfall, including rainfall on wet soil",
        ),
        (
            "antecedent_wetness_signal",
            categories.isin(
                ["rainfall_on_wet_soil_signal", "antecedent_wetness_signal"]
            ),
            "Wet antecedent state, with or without a strong rainfall trigger",
        ),
        (
            "weak_snow_background_only",
            categories == "weak_snow_background",
            "Residual snow present without rainfall/wetness threshold exceedance",
        ),
        (
            "unresolved_or_insufficient",
            categories.isin(["unresolved_low_signal", "insufficient_data"]),
            "No threshold signal or insufficient data",
        ),
    ]
    return pd.DataFrame(
        [
            {
                "headline_metric": name,
                "n_events": int(mask.sum()),
                "percent_of_remaining_events": float(mask.sum() / total * 100),
                "definition": definition,
            }
            for name, mask, definition in rows
        ]
    )


def validate_args(args: argparse.Namespace) -> None:
    if not 0 < args.minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be in (0, 1]")
    if args.rain_temperature <= args.snow_temperature:
        raise ValueError("rain_temperature must exceed snow_temperature")


def main() -> int:
    args = parse_args()
    validate_args(args)
    events = load_remaining_events(args.swe_events, args.limit_basins)
    if args.limit_basins is None:
        if len(events) != EXPECTED_EVENTS:
            raise ValueError(f"Expected {EXPECTED_EVENTS:,} events, found {len(events):,}")
        if events["basin_id"].nunique() != EXPECTED_BASINS:
            raise ValueError(
                f"Expected {EXPECTED_BASINS} basins, found {events['basin_id'].nunique()}"
            )
    files = basin_file_index(args.caravan_dir, set(events["basin_id"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    diagnostics, basin_qa = compute_event_features(events, files, args)
    labels = classify_events(diagnostics, **SENSITIVITY_RULES["primary"])
    diagnostics = pd.concat([diagnostics, labels], axis=1)
    diagnostics["peak_month"] = pd.to_datetime(diagnostics["peak_date"]).dt.month

    categories = category_summary(diagnostics)
    headline = headline_summary(diagnostics)
    sensitivity = sensitivity_summary(diagnostics)
    by_scenario = grouped_summary(diagnostics, "scenario")
    by_month = grouped_summary(diagnostics, "peak_month")

    diagnostics.to_csv(
        args.output_dir / "remaining_mixed_event_diagnostics.csv", index=False
    )
    categories.to_csv(
        args.output_dir / "remaining_mixed_primary_categories.csv", index=False
    )
    headline.to_csv(
        args.output_dir / "remaining_mixed_headline_counts.csv", index=False
    )
    sensitivity.to_csv(
        args.output_dir / "remaining_mixed_threshold_sensitivity.csv", index=False
    )
    by_scenario.to_csv(
        args.output_dir / "remaining_mixed_categories_by_scenario.csv", index=False
    )
    by_month.to_csv(
        args.output_dir / "remaining_mixed_categories_by_month.csv", index=False
    )
    basin_qa.to_csv(args.output_dir / "basin_input_qa.csv", index=False)

    metadata = {
        "purpose": "descriptive diagnosis of non-snow-dominated mixed events",
        "causal_inference": False,
        "n_remaining_events": int(len(diagnostics)),
        "n_basins": int(diagnostics["basin_id"].nunique()),
        "n_diagnostic_eligible": int(diagnostics["diagnostic_eligible"].sum()),
        "soil_definition": {
            "surface": "ERA5-Land layer 1, 0-7 cm",
            "root_zone": "depth-weighted layers 1-3, 0-100 cm",
            "deep": "ERA5-Land layer 4, 100-289 cm",
        },
        "timing": {
            "soil": "7-day mean ending one day before peak",
            "rain": "3-day and 7-day liquid precipitation ending on peak day",
        },
        "normalization": "within basin and calendar month empirical percentile",
        "primary_thresholds": SENSITIVITY_RULES["primary"],
        "sensitivity_thresholds": SENSITIVITY_RULES,
        "minimum_coverage": args.minimum_coverage,
        "temperature_partition_c": {
            "all_snow_at_or_below": args.snow_temperature,
            "all_rain_at_or_above": args.rain_temperature,
        },
        "interpretation_guardrail": (
            "Categories are threshold-based hydroclimatic signals, not proven event causes. "
            "ERA5-Land soil water is modeled reanalysis data."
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
    print("\nPrimary diagnostic categories")
    print(categories.to_string(index=False))
    print("\nHeadline counts")
    print(headline.to_string(index=False))
    print(f"\nOutputs: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
