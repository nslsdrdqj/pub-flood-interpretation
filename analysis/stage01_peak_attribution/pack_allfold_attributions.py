#!/usr/bin/env python3
"""Validate and package all-fold Regional/Local attribution outputs for DTW."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import zipfile
from pathlib import Path

import pandas as pd


REQUIRED_FILES = (
    "attributions.npz",
    "event_index.csv",
    "lag_profile_summary.csv",
    "run_metadata.json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attribution-root", type=Path, required=True)
    parser.add_argument("--output-zip", type=Path, required=True)
    parser.add_argument(
        "--scenarios", nargs="+", default=["early_to_late", "late_to_early"]
    )
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["regional", "local"],
        default=["regional", "local"],
    )
    return parser.parse_args()


def load_index(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"basin_id": str})
    required = {"scenario", "basin_id", "peak_date"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    frame["basin_id"] = frame["basin_id"].str.zfill(8)
    frame["peak_date"] = pd.to_datetime(frame["peak_date"], errors="raise").dt.strftime("%Y-%m-%d")
    frame["event_id"] = (
        frame["scenario"].astype(str)
        + "|"
        + frame["basin_id"]
        + "|"
        + frame["peak_date"]
    )
    if frame["event_id"].duplicated().any():
        raise ValueError(f"{path}: duplicate events")
    return frame


def validate_group(path: Path, expected_scope: str, scenario: str, fold: int) -> pd.DataFrame:
    missing = [name for name in REQUIRED_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{path}: missing {missing}")
    metadata = json.loads((path / "run_metadata.json").read_text(encoding="utf-8"))
    if metadata.get("scope") != expected_scope:
        raise ValueError(f"{path}: scope={metadata.get('scope')!r}, expected {expected_scope!r}")
    if metadata.get("scenario") != scenario:
        raise ValueError(f"{path}: scenario mismatch")
    regional_fold = metadata.get("regional_fold")
    if expected_scope == "regional-unseen" and int(regional_fold) != fold:
        raise ValueError(f"{path}: regional_fold={regional_fold}, expected {fold}")
    index = load_index(path / "event_index.csv")
    if set(index["scenario"]) != {scenario}:
        raise ValueError(f"{path}: event-index scenario mismatch")
    return index


def main() -> int:
    args = parse_args()
    root = args.attribution_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if any(fold < 1 or fold > 10 for fold in args.folds):
        raise ValueError("--folds values must be in 1..10")

    groups: list[Path] = []
    summary: list[dict] = []
    for scenario in args.scenarios:
        for fold in args.folds:
            regional = root / scenario / f"regional-unseen_fold_{fold:02d}"
            local = root / scenario / f"local_fold_{fold:02d}"
            indexes: dict[str, pd.DataFrame] = {}
            selected_groups: list[Path] = []
            if "regional" in args.models:
                indexes["regional"] = validate_group(
                    regional, "regional-unseen", scenario, fold
                )
                selected_groups.append(regional)
            if "local" in args.models:
                indexes["local"] = validate_group(local, "local", scenario, fold)
                selected_groups.append(local)
            groups.extend(selected_groups)
            event_sets = {
                model: set(index["event_id"]) for model, index in indexes.items()
            }
            if len(event_sets) == 2 and event_sets["regional"] != event_sets["local"]:
                raise ValueError(
                    f"{scenario}/fold_{fold:02d}: Regional/Local event sets differ; "
                    f"Regional-only={len(event_sets['regional'] - event_sets['local'])}, "
                    f"Local-only={len(event_sets['local'] - event_sets['regional'])}"
                )
            summary.append(
                {
                    "scenario": scenario,
                    "fold": fold,
                    "event_counts": {
                        model: len(events) for model, events in event_sets.items()
                    },
                    "groups": [path.name for path in selected_groups],
                }
            )

    args.output_zip.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{args.output_zip.stem}_", suffix=".tmp", dir=args.output_zip.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        with zipfile.ZipFile(
            temporary, mode="w", compression=zipfile.ZIP_DEFLATED, allowZip64=True
        ) as archive:
            for group in groups:
                for name in REQUIRED_FILES:
                    source = group / name
                    archive_name = (Path(root.name) / group.relative_to(root) / name).as_posix()
                    archive.write(source, archive_name)
            archive.writestr(
                (Path(root.name) / "allfold_package_manifest.json").as_posix(),
                json.dumps(
                    {
                        "attribution_root": str(root),
                        "scenarios": args.scenarios,
                        "folds": args.folds,
                        "models": args.models,
                        "n_groups": len(groups),
                        "groups": summary,
                    },
                    indent=2,
                )
                + "\n",
            )
        os.replace(temporary, args.output_zip)
    finally:
        temporary.unlink(missing_ok=True)

    totals = {
        model: sum(row["event_counts"].get(model, 0) for row in summary)
        for model in args.models
    }
    print(f"Packaged {len(groups)} result groups; event totals={totals}")
    print(f"Archive: {args.output_zip.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
