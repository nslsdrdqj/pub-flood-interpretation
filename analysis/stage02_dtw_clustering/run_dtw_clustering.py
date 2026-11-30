"""DTW-KMeans sweep (k=3..4) for 180-day flood attribution sequences.

Regional and Local attribution sequences are clustered separately. Every
physical flood event is represented by an [180, 2] array ordered as
[precipitation, temperature]. Signed GradientSHAP values are converted to
absolute values and jointly L1-normalized over all 360 entries, matching the
all-event attribution summary prepared in stage 05.

All events are used to fit each DTW-KMeans model. DTW silhouette scores use one
fixed, model-matched, stratified sample of physical events because a full
12,366 x 12,366 DTW distance calculation is prohibitively expensive. The exact
sample IDs, size, and seed are saved with the outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm.auto import tqdm
from tslearn.clustering import TimeSeriesKMeans, silhouette_score


WINDOW_LENGTH = 180
FEATURE_NAMES = ["prcp", "tmean"]
MODELS = ["regional", "local"]
SCENARIOS = ["early_to_late", "late_to_early"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("LSTM_gradientshap_lag180_results_20260918_164339.zip"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/stage02_dtw_clustering/outputs"),
    )
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument(
        "--scenarios", nargs="+", choices=SCENARIOS, default=SCENARIOS
    )
    parser.add_argument(
        "--basin-list",
        type=Path,
        default=None,
        help="CSV containing one basin_id column; only these basins are clustered.",
    )
    parser.add_argument("--k-min", type=int, default=3)
    parser.add_argument("--k-max", type=int, default=4)
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--max-iter-barycenter", type=int, default=15)
    parser.add_argument("--n-init", type=int, default=3)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--parallel-fits",
        type=int,
        default=1,
        help="Independent model/k fits to run concurrently.",
    )
    parser.add_argument("--silhouette-sample-size", type=int, default=1000)
    parser.add_argument("--random-seed", type=int, default=20260919)
    parser.add_argument(
        "--smoke-events",
        type=int,
        default=None,
        help="Deterministically restrict each model to this many matched events.",
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_basin_list(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    frame = pd.read_csv(path, dtype=str)
    if "basin_id" not in frame.columns:
        raise ValueError(f"{path}: expected a basin_id column")
    basin_ids = frame["basin_id"].str.strip().str.zfill(8)
    if basin_ids.isna().any() or (basin_ids == "").any():
        raise ValueError(f"{path}: basin_id contains missing values")
    if basin_ids.duplicated().any():
        duplicates = basin_ids[basin_ids.duplicated()].head(10).tolist()
        raise ValueError(f"{path}: duplicate basin_id values {duplicates}")
    return set(basin_ids)


def basin_list_sha256(basin_ids: set[str] | None) -> str | None:
    if basin_ids is None:
        return None
    content = "\n".join(sorted(basin_ids)).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def model_from_group(group: str) -> str:
    scope = group.rsplit("/", 1)[-1]
    if scope.startswith("local_"):
        return "local"
    if scope.startswith("regional-"):
        return "regional"
    raise ValueError(f"Cannot identify model from {group}")


def cohort_from_group(group: str) -> str:
    scope = group.rsplit("/", 1)[-1]
    match = re.search(r"(?:local|regional-unseen)_fold_(\d{2})$", scope)
    if match:
        return f"fold{match.group(1)}_unseen"
    matches = re.findall(r"seen_fold_(\d{2})", scope)
    if matches:
        return f"fold{matches[-1]}_seen"
    raise ValueError(f"Cannot identify cohort from {group}")


def formal_groups(archive: zipfile.ZipFile) -> list[str]:
    groups = sorted(
        name.rsplit("/", 1)[0]
        for name in archive.namelist()
        if name.endswith("/event_index.csv") and "_smoke_" not in name
    )
    if not groups:
        raise RuntimeError("No formal attribution result groups found")
    return groups


def build_normalized_cache(
    archive_path: Path,
    cache_dir: Path,
    requested_models: list[str],
    requested_scenarios: list[str],
    requested_basins: set[str] | None,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "event_manifest.csv"
    array_paths = {
        model: cache_dir / f"{model}_absolute_l1_normalized.npy"
        for model in requested_models
    }
    metadata_path = cache_dir / "cache_metadata.json"
    archive_hash = file_sha256(archive_path)

    if (
        manifest_path.is_file()
        and metadata_path.is_file()
        and all(path.is_file() for path in array_paths.values())
    ):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("archive_sha256") == archive_hash
            and metadata.get("window_length") == WINDOW_LENGTH
            and metadata.get("feature_names") == FEATURE_NAMES
            and metadata.get("models") == requested_models
            and metadata.get("scenarios") == requested_scenarios
            and metadata.get("basin_list_sha256")
            == basin_list_sha256(requested_basins)
        ):
            arrays = {
                model: np.load(path, mmap_mode="r") for model, path in array_paths.items()
            }
            manifest = pd.read_csv(manifest_path, dtype={"basin_id": str})
            return arrays, manifest

    blocks: dict[str, list[np.ndarray]] = {model: [] for model in requested_models}
    manifests: list[pd.DataFrame] = []
    with zipfile.ZipFile(archive_path) as archive:
        for group in formal_groups(archive):
            model = model_from_group(group)
            if model not in requested_models:
                continue
            cohort = cohort_from_group(group)
            index = pd.read_csv(
                archive.open(f"{group}/event_index.csv"), dtype={"basin_id": str}
            )
            index["basin_id"] = index["basin_id"].str.zfill(8)
            with np.load(
                io.BytesIO(archive.read(f"{group}/attributions.npz")),
                allow_pickle=False,
            ) as payload:
                attribution = payload["attribution_mm_day"].astype(np.float64, copy=True)
                feature_names = payload["feature_names"].tolist()
            expected = (len(index), WINDOW_LENGTH, len(FEATURE_NAMES))
            if attribution.shape != expected:
                raise RuntimeError(f"Unexpected shape {attribution.shape} in {group}")
            if feature_names != FEATURE_NAMES:
                raise RuntimeError(f"Unexpected feature order {feature_names} in {group}")
            if not np.isfinite(attribution).all():
                raise RuntimeError(f"Non-finite attribution in {group}")

            selected = index["scenario"].isin(requested_scenarios)
            if requested_basins is not None:
                selected &= index["basin_id"].isin(requested_basins)
            if not selected.any():
                continue
            index = index.loc[selected].reset_index(drop=True)
            attribution = attribution[selected.to_numpy()]

            # Each event has one denominator across both variables and all lags.
            # The fit compares relative attribution profiles across events.
            absolute = np.abs(attribution)
            denominator = absolute.sum(axis=(1, 2), keepdims=True)
            if not np.isfinite(denominator).all() or np.any(denominator <= 0):
                raise RuntimeError(f"Invalid normalization denominator in {group}")
            normalized = (absolute / denominator).astype(np.float32)
            if not np.allclose(normalized.sum(axis=(1, 2)), 1.0, rtol=0, atol=2e-7):
                raise RuntimeError(f"Normalization assertion failed in {group}")
            blocks[model].append(normalized)

            current = index[["scenario", "basin_id", "peak_date"]].copy()
            current["model"] = model
            current["cohort"] = cohort
            current["source_group"] = group
            current["event_id"] = (
                current["scenario"].astype(str)
                + "|"
                + current["basin_id"].astype(str)
                + "|"
                + current["peak_date"].astype(str)
            )
            current["array_index"] = np.arange(len(current))
            manifests.append(current)

    missing_models = [model for model in requested_models if not blocks[model]]
    if missing_models:
        raise RuntimeError(
            f"No events remain after filtering for models {missing_models}"
        )
    arrays_memory = {
        model: np.concatenate(blocks[model], axis=0) for model in requested_models
    }
    manifest = pd.concat(manifests, ignore_index=True)
    if requested_basins is not None:
        present = set(manifest["basin_id"])
        missing_basins = sorted(requested_basins - present)
        if missing_basins:
            raise RuntimeError(
                f"{len(missing_basins)} requested basins have no selected events; "
                f"first values: {missing_basins[:10]}"
            )
    for model in requested_models:
        model_manifest = manifest.loc[manifest["model"] == model].reset_index(drop=True)
        model_manifest.loc[:, "array_index"] = np.arange(len(model_manifest))
        manifest.loc[manifest["model"] == model, "array_index"] = model_manifest[
            "array_index"
        ].to_numpy()
        if len(model_manifest) != len(arrays_memory[model]):
            raise RuntimeError(f"Array and manifest counts differ for {model}")
        if model_manifest["event_id"].duplicated().any():
            raise RuntimeError(f"Duplicate events within {model}")
        np.save(array_paths[model], arrays_memory[model])

    if set(requested_models) == set(MODELS):
        regional_ids = set(manifest.loc[manifest["model"] == "regional", "event_id"])
        local_ids = set(manifest.loc[manifest["model"] == "local", "event_id"])
        if regional_ids != local_ids:
            raise RuntimeError("Regional and Local event sets differ")

    manifest.to_csv(manifest_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                "archive": str(archive_path.resolve()),
                "archive_sha256": archive_hash,
                "window_length": WINDOW_LENGTH,
                "feature_names": FEATURE_NAMES,
                "models": requested_models,
                "scenarios": requested_scenarios,
                "basin_list_sha256": basin_list_sha256(requested_basins),
                "n_requested_basins": (
                    None if requested_basins is None else len(requested_basins)
                ),
                "normalization": "abs(phi) / sum_abs_phi_over_180_lags_and_both_features",
                "events_per_model": {
                    model: int(len(arrays_memory[model])) for model in requested_models
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    arrays = {model: np.load(path, mmap_mode="r") for model, path in array_paths.items()}
    return arrays, manifest


def matched_event_sample(
    manifest: pd.DataFrame,
    sample_size: int,
    random_seed: int,
) -> pd.DataFrame:
    reference_model = "local" if "local" in set(manifest["model"]) else manifest["model"].iloc[0]
    physical = (
        manifest.loc[manifest["model"] == reference_model, [
            "event_id",
            "scenario",
            "basin_id",
            "peak_date",
            "cohort",
        ]]
        .drop_duplicates("event_id")
        .reset_index(drop=True)
    )
    if sample_size >= len(physical):
        return physical.copy()
    strata = physical["scenario"].astype(str) + "|" + physical["cohort"].astype(str)
    splitter = StratifiedShuffleSplit(
        n_splits=1, train_size=sample_size, random_state=random_seed
    )
    sample_indices, _ = next(splitter.split(physical, strata))
    return physical.iloc[np.sort(sample_indices)].reset_index(drop=True)


def restrict_matched_events(
    arrays: dict[str, np.ndarray],
    manifest: pd.DataFrame,
    event_ids: set[str],
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    restricted_arrays: dict[str, np.ndarray] = {}
    restricted_manifest: list[pd.DataFrame] = []
    for model in arrays:
        frame = manifest.loc[
            (manifest["model"] == model) & manifest["event_id"].isin(event_ids)
        ].copy()
        frame = frame.sort_values("event_id").reset_index(drop=True)
        indices = frame["array_index"].to_numpy(dtype=int)
        restricted_arrays[model] = np.asarray(arrays[model][indices], dtype=np.float32)
        frame["array_index"] = np.arange(len(frame))
        restricted_manifest.append(frame)
    combined = pd.concat(restricted_manifest, ignore_index=True)
    return restricted_arrays, combined


def model_manifest(manifest: pd.DataFrame, model: str) -> pd.DataFrame:
    frame = manifest.loc[manifest["model"] == model].copy()
    return frame.sort_values("array_index").reset_index(drop=True)


def centroid_table(centers: np.ndarray, model: str, k: int) -> pd.DataFrame:
    lags = np.arange(WINDOW_LENGTH, 0, -1)
    blocks: list[pd.DataFrame] = []
    for cluster_index in range(k):
        blocks.append(
            pd.DataFrame(
                {
                    "model": model,
                    "k": k,
                    "cluster": cluster_index + 1,
                    "lag_day": lags,
                    "P_centroid": centers[cluster_index, :, 0],
                    "T_centroid": centers[cluster_index, :, 1],
                }
            )
        )
    return pd.concat(blocks, ignore_index=True)


def result_complete(result_dir: Path, expected: dict[str, object]) -> bool:
    metadata_path = result_dir / "metrics.json"
    required = [
        metadata_path,
        result_dir / "assignments.csv",
        result_dir / "cluster_centers.npy",
        result_dir / "centroid_profiles.csv",
        result_dir / "cluster_sizes.csv",
        result_dir / "model.joblib",
    ]
    if not all(path.is_file() for path in required):
        return False
    actual = json.loads(metadata_path.read_text(encoding="utf-8"))
    return all(actual.get(key) == value for key, value in expected.items())


def fit_one(
    sequences: np.ndarray,
    manifest: pd.DataFrame,
    silhouette_ids: set[str],
    model_name: str,
    k: int,
    args: argparse.Namespace,
    result_dir: Path,
) -> dict[str, object]:
    result_dir.mkdir(parents=True, exist_ok=True)
    seed = args.random_seed + k + (1000 if model_name == "local" else 0)
    expected = {
        "model": model_name,
        "k": k,
        "n_events": int(len(sequences)),
        "window_length": WINDOW_LENGTH,
        "random_seed": seed,
        "n_init": args.n_init,
        "max_iter": args.max_iter,
        "max_iter_barycenter": args.max_iter_barycenter,
        "metric": "dtw",
        "silhouette_sample_size": int(len(silhouette_ids)),
    }
    if args.resume and result_complete(result_dir, expected):
        return json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))

    start = time.perf_counter()
    estimator = TimeSeriesKMeans(
        n_clusters=k,
        metric="dtw",
        n_init=args.n_init,
        max_iter=args.max_iter,
        max_iter_barycenter=args.max_iter_barycenter,
        tol=1e-6,
        n_jobs=args.n_jobs,
        random_state=seed,
        verbose=0,
        init="k-means++",
        dtw_inertia=True,
    )
    labels = estimator.fit_predict(sequences)
    fit_seconds = time.perf_counter() - start

    silhouette_mask = manifest["event_id"].isin(silhouette_ids).to_numpy()
    sample_x = np.asarray(sequences[silhouette_mask], dtype=np.float64)
    sample_labels = labels[silhouette_mask]
    unique_sample_labels = np.unique(sample_labels)
    if len(unique_sample_labels) != k:
        raise RuntimeError(
            f"Silhouette sample for {model_name}/k={k} has only "
            f"{len(unique_sample_labels)} clusters"
        )
    silhouette_start = time.perf_counter()
    silhouette = float(
        silhouette_score(
            sample_x,
            sample_labels,
            metric="dtw",
            n_jobs=args.n_jobs,
            verbose=0,
        )
    )
    silhouette_seconds = time.perf_counter() - silhouette_start

    assignments = manifest.copy()
    assignments["cluster"] = labels.astype(int) + 1
    assignments.to_csv(result_dir / "assignments.csv", index=False)
    np.save(result_dir / "cluster_centers.npy", estimator.cluster_centers_)
    centroid_table(estimator.cluster_centers_, model_name, k).to_csv(
        result_dir / "centroid_profiles.csv", index=False
    )
    sizes = (
        assignments.groupby("cluster")
        .size()
        .rename("n_events")
        .reindex(range(1, k + 1), fill_value=0)
        .reset_index()
    )
    sizes["fraction"] = sizes["n_events"] / len(assignments)
    sizes.to_csv(result_dir / "cluster_sizes.csv", index=False)
    joblib.dump(estimator, result_dir / "model.joblib", compress=3)

    metrics = {
        **expected,
        "silhouette_score_dtw": silhouette,
        "inertia": float(estimator.inertia_),
        "n_iter": int(estimator.n_iter_),
        "fit_seconds": fit_seconds,
        "silhouette_seconds": silhouette_seconds,
        "cluster_sizes": {
            str(int(row.cluster)): int(row.n_events) for row in sizes.itertuples()
        },
    }
    (result_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


def main() -> int:
    args = parse_args()
    if args.k_min < 2 or args.k_max < args.k_min:
        raise ValueError("Require 2 <= k_min <= k_max")
    if args.parallel_fits < 1:
        raise ValueError("parallel_fits must be at least 1")
    if args.silhouette_sample_size < args.k_max + 1:
        raise ValueError("Silhouette sample is too small for requested cluster counts")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    requested_basins = load_basin_list(args.basin_list)

    arrays, manifest = build_normalized_cache(
        args.archive,
        args.output_dir / "cache",
        args.models,
        args.scenarios,
        requested_basins,
    )
    physical_count = manifest["event_id"].nunique()
    if args.smoke_events is not None:
        if args.smoke_events < args.k_max + 1:
            raise ValueError("smoke_events must exceed k_max")
        smoke = matched_event_sample(manifest, args.smoke_events, args.random_seed + 77)
        arrays, manifest = restrict_matched_events(
            arrays, manifest, set(smoke["event_id"])
        )
        run_root = args.output_dir / f"smoke_n{args.smoke_events}"
    else:
        run_root = args.output_dir / "formal"
    run_root.mkdir(parents=True, exist_ok=True)

    available_events = manifest["event_id"].nunique()
    silhouette_n = min(args.silhouette_sample_size, available_events)
    silhouette_sample = matched_event_sample(
        manifest, silhouette_n, args.random_seed
    )
    silhouette_sample.to_csv(run_root / "silhouette_sample_manifest.csv", index=False)
    silhouette_ids = set(silhouette_sample["event_id"])

    run_config = {
        "archive": str(args.archive.resolve()),
        "archive_sha256": file_sha256(args.archive),
        "models": args.models,
        "scenarios": args.scenarios,
        "basin_list": (
            None if args.basin_list is None else str(args.basin_list.resolve())
        ),
        "basin_list_sha256": basin_list_sha256(requested_basins),
        "n_requested_basins": (
            None if requested_basins is None else len(requested_basins)
        ),
        "k_values": list(range(args.k_min, args.k_max + 1)),
        "window_length": WINDOW_LENGTH,
        "feature_names": FEATURE_NAMES,
        "normalization": "abs(phi) / sum_abs_phi_over_180_lags_and_both_features",
        "metric": "dtw",
        "global_constraint": None,
        "n_init": args.n_init,
        "max_iter": args.max_iter,
        "max_iter_barycenter": args.max_iter_barycenter,
        "n_jobs": args.n_jobs,
        "parallel_fits": args.parallel_fits,
        "random_seed": args.random_seed,
        "source_unique_physical_events": int(physical_count),
        "fit_events_per_model": int(available_events),
        "silhouette_sample_size": int(silhouette_n),
        "silhouette_sample_is_matched_across_models": True,
        "smoke_events": args.smoke_events,
    }
    (run_root / "run_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )

    tasks = [(model, k) for model in args.models for k in range(args.k_min, args.k_max + 1)]
    results: list[dict[str, object]] = []
    progress = tqdm(tasks, desc="DTW clustering", unit="fit")
    futures = {}
    with ProcessPoolExecutor(max_workers=min(args.parallel_fits, len(tasks))) as executor:
        for model_name, k in tasks:
            frame = model_manifest(manifest, model_name)
            sequences = np.asarray(arrays[model_name], dtype=np.float32)
            if len(frame) != len(sequences):
                raise RuntimeError(f"Sequence/manifest mismatch for {model_name}")
            future = executor.submit(
                fit_one,
                sequences,
                frame,
                silhouette_ids,
                model_name,
                k,
                args,
                run_root / model_name / f"k{k:02d}",
            )
            futures[future] = (model_name, k)

        for future in as_completed(futures):
            model_name, k = futures[future]
            metrics = future.result()
            results.append(metrics)
            partial = pd.DataFrame(results).sort_values(["model", "k"])
            partial.to_csv(run_root / "k_sweep_metrics_partial.csv", index=False)
            progress.set_postfix(completed=f"{model_name}/k{k}")
            progress.update(1)
    progress.close()

    metrics_table = pd.DataFrame(results).sort_values(["model", "k"])
    metrics_table.to_csv(run_root / "k_sweep_metrics.csv", index=False)
    best = (
        metrics_table.loc[
            metrics_table.groupby("model")["silhouette_score_dtw"].idxmax(),
            ["model", "k", "silhouette_score_dtw", "inertia"],
        ]
        .sort_values("model")
        .reset_index(drop=True)
    )
    best.to_csv(run_root / "best_k_by_silhouette.csv", index=False)
    print(metrics_table[["model", "k", "silhouette_score_dtw", "inertia", "fit_seconds", "silhouette_seconds"]].to_string(index=False))
    print("\nBest k by sampled DTW silhouette:")
    print(best.to_string(index=False))
    print(f"Outputs: {run_root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
