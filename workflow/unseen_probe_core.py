"""Guards for held-out encoders; no runoff-model training or data mutation."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from workflow.attribute_flood_peaks import _validate_checkpoint
from workflow.experiment_splits import get_temporal_split
from workflow.lstm_training import KRATZERT_2019_STRATEGY_ID
from workflow.paired_scaler_compatibility import verify_eligibility_compatibility


def unseen_path(project, scenario, target_fold):
    if int(target_fold) not in range(1, 11):
        raise ValueError("Target fold must be 1..10")
    return Path(project) / "runs" / scenario / "regional" / f"fold_{int(target_fold):02d}" / "final_model.pt"


def validate_unseen(checkpoint, scenario, basin, fold, scaler):
    request = SimpleNamespace(scenario=scenario, sequence_length=365, lead_days=0,
                              scope="regional-unseen", fold=int(fold))
    _validate_checkpoint(checkpoint, request, basin)
    metadata, config = checkpoint["run_metadata"], checkpoint["model_config"]
    training = metadata.get("training_basins", [])
    if not training or basin in training or basin not in metadata.get("unseen_test_basins", []):
        raise ValueError("Target is not certified held out by this checkpoint")
    if basin in scaler.training_basins or basin not in scaler.unseen_basins or int(scaler.fold_id) != int(fold):
        raise ValueError("Target is not in the matching scaler's held-out fold")
    if set(training) != set(scaler.training_basins) or len(training) != len(scaler.training_basins):
        raise ValueError("Checkpoint/scaler Regional training populations differ")
    if checkpoint.get("epoch") != 30 or metadata.get("training_strategy_id") != KRATZERT_2019_STRATEGY_ID:
        raise ValueError("Expected the approved final epoch-30 Regional checkpoint")
    if metadata.get("test_used_for_selection") is not False:
        raise ValueError("Checkpoint does not certify no Test selection")
    if metadata.get("temporal_split") != get_temporal_split(scenario).as_dict():
        raise ValueError("Checkpoint temporal split differs")
    if config["dynamic_input_size"] != 2 or config["static_input_size"] != 27:
        raise ValueError("Expected P/T plus 27 static inputs")
    if config["num_layers"] != 1 or config["output_size"] != 1 or scaler.sequence_length != 365 or scaler.lead_days != 0:
        raise ValueError("Expected one-layer scalar lead0, 365-row LSTM")
    reference = metadata.get("scaler_path", checkpoint.get("scaler_reference", ""))
    if Path(str(reference).replace("\\", "/")).name != f"scaler_fold_{int(fold):02d}.json":
        raise ValueError("Checkpoint uses a different fold scaler")
    for name in ("dynamic_features", "static_features", "target_source_unit", "target_model_unit", "target_conversion"):
        if metadata.get(name) != getattr(scaler, name):
            raise ValueError("Scaler metadata differs: " + name)
    # A training-population witness verifies the old helper's byte-level Regional
    # compatibility case; the actual target's held-out identity was checked above.
    compatibility = verify_eligibility_compatibility(metadata, scaler, "regional", training[0])
    return dict(scope="regional-unseen", target_fold=int(fold), regional_fold=int(fold),
                target_absent_from_training=True, eligibility=compatibility)


def assert_matching_endpoint_tables(left, right, date_columns):
    """Compare timestamps, not resolution-dependent datetime storage integers.

    CSV parsing and newly constructed tables may use us and ns respectively.
    Casting both copies to ns preserves NaT and sub-day differences; do not
    round dates, mutate source tables or relax the endpoint/status checks.
    """
    left, right = left.copy(), right.copy()
    for frame in (left, right):
        for column in date_columns:
            frame[column] = pd.to_datetime(frame[column], errors="raise").astype("datetime64[ns]")
    pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True)


def union_positions(*positions):
    originals = [np.asarray(p) for p in positions]
    arrays = [np.asarray(p, dtype=np.int64) for p in originals]
    if any(p.ndim != 1 or np.any(p < 364) or not np.array_equal(p, original) for p, original in zip(arrays, originals)):
        raise ValueError("State windows need integer endpoints >=364")
    return np.unique(np.concatenate(arrays)) if arrays else np.empty(0, dtype=np.int64)


def map_states(union, extracted, positions, valid, n_rows):
    union, positions = np.asarray(union), np.asarray(positions, dtype=np.int64)
    locations = np.searchsorted(union, positions)
    if len(positions) and (np.any(locations >= len(union)) or not np.array_equal(union[locations], positions)):
        raise ValueError("Requested state endpoint is not in the extracted union")
    if int(np.sum(valid)) != len(positions):
        raise ValueError("State placement mask differs")
    out = np.full((n_rows, extracted.shape[1]), np.nan, dtype=np.float32)
    out[valid] = extracted[locations]
    return out


def verify_baselines(new, old, keys):
    a = new[new.readout.eq("B")].set_index(keys).sort_index()
    b = old[old.readout.eq("B")].set_index(keys).sort_index()
    pd.testing.assert_index_equal(a.index, b.index)
    np.testing.assert_array_equal(a.n, b.n)
    np.testing.assert_allclose(a.mse, b.mse, rtol=1e-8, atol=1e-10, equal_nan=True)


def score_points(metrics, keys, minimum=0):
    if metrics.duplicated(keys + ["readout"]).any():
        raise ValueError("Duplicate score keys")
    wide = metrics.pivot(index=keys, columns="readout", values="gain_vs_B")
    counts = metrics.pivot(index=keys, columns="readout", values="n")
    seeds = [f"B+random_{s}" for s in (20261016, 20261017, 20261018)]
    random = wide[seeds].median(axis=1).where(wide[seeds].notna().all(axis=1))
    values = {"Trained": wide["B+c"], "Random": random, "Mismatch": wide["B+c_mismatched"]}
    return pd.concat([value.where(counts.min(axis=1).ge(minimum)).rename("value").reset_index().assign(method=name)
                      for name, value in values.items()], ignore_index=True)
