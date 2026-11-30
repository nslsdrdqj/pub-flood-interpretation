"""Evidence-bound compatibility for the historical fold03 eligibility correction."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path


REFERENCE_DIR = Path(__file__).resolve().parent / "analysis/stage08_state_probing/compatibility"
OLD_ELIGIBILITY = "8dd94c5239f871deb0e02287a1d9b14179f1ca5e8080ce9a5c55af76575ad4bb"
NEW_ELIGIBILITY = "2f72d797e05f90967d70fca25184320fae1576327041f70428127c6e331e60ea"
REFERENCE_SCALER_SHA256 = "b18b104b9b279f7ee06decef58d09814b964f0f8033acd152c0b5c2c84f7c697"


def verify_eligibility_compatibility(metadata, scaler, role, basin):
    old_hash = metadata.get("eligibility_sha256")
    current_hash = scaler.eligibility_sha256
    evidence = {"checkpoint_eligibility_sha256": old_hash,
                "current_eligibility_sha256": current_hash}
    if old_hash and old_hash == current_hash:
        return {**evidence, "status": "exact_match"}

    # No generic hash override: this historical change has byte-level evidence.
    context = (old_hash == OLD_ELIGIBILITY and current_hash == NEW_ELIGIBILITY
               and metadata.get("scenario_id") == "late_to_early"
               and metadata.get("fold_id") == 3
               and getattr(scaler, "scenario_id", None) == "late_to_early"
               and getattr(scaler, "fold_id", None) == 3)
    if not context:
        raise ValueError("Checkpoint/scaler eligibility hashes differ without a verified compatibility case: "
                         f"role={role}, checkpoint={old_hash}, scaler={current_hash}")

    manifest_bytes = (REFERENCE_DIR / "late_to_early_eligibility_after_fix.csv").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != NEW_ELIGIBILITY:
        raise ValueError("Archived eligibility evidence checksum differs")
    current_row = b"06291500,3,True,,"
    previous_row = b"06291500,3,False,no_epoch_selection_window,"
    if manifest_bytes.count(current_row) != 1:
        raise ValueError("Historical eligibility correction is not unique")
    reconstructed = manifest_bytes.replace(current_row, previous_row, 1)
    if hashlib.sha256(reconstructed).hexdigest() != OLD_ELIGIBILITY:
        raise ValueError("Historical eligibility correction does not reproduce checkpoint hash")

    scaler_bytes = (REFERENCE_DIR / "late_to_early_fold03_after_fix.json").read_bytes()
    if hashlib.sha256(scaler_bytes).hexdigest() != REFERENCE_SCALER_SHA256:
        raise ValueError("Archived scaler evidence checksum differs")
    reference = json.loads(scaler_bytes.decode("utf-8-sig"))
    current = asdict(scaler)
    changed_fields = sorted(k for k in set(reference) | set(current)
                            if reference.get(k) != current.get(k))
    if changed_fields:
        raise ValueError("Legacy eligibility case has changed scaler fields; refusing compatibility: "
                         + ", ".join(changed_fields))

    # The repaired basin was held out of this fold. Regional Q scaling uses the
    # other nine folds; dynamic moments are per basin, static moments use all
    # original basins regardless of eligibility. None changes for fold03.
    corrected_basin = "06291500"
    training = metadata.get("training_basins", [])
    unseen = metadata.get("unseen_test_basins", [])
    historical_unseen = set(reference["unseen_basins"]) - {corrected_basin}
    if role == "regional":
        population_ok = (training == reference["training_basins"]
                         and set(unseen) == historical_unseen
                         and len(unseen) == len(historical_unseen)
                         and basin in training and corrected_basin not in training)
    elif role == "local":
        population_ok = (training == [basin] and unseen == [basin]
                         and basin in historical_unseen and corrected_basin not in training)
    else:
        population_ok = False
    if not population_ok:
        raise ValueError("Legacy eligibility case training/test population differs from historical evidence")
    for name in ("dynamic_features", "target_source_unit", "target_model_unit", "target_conversion"):
        if metadata.get(name) != reference[name]:
            raise ValueError(f"Legacy eligibility case metadata differs: {name}")
    static = reference["static_features"] if role == "regional" else []
    if metadata.get("static_features") != static:
        raise ValueError("Legacy eligibility case static feature order differs")
    return {**evidence, "status": "verified_fold03_06291500_manifest_only_change",
            "reference_scaler_sha256": REFERENCE_SCALER_SHA256,
            "changed_manifest_basin": corrected_basin,
            "scaler_comparison": "all current fields exactly equal archived post-fix scaler",
            "scaling_population": "corrected basin outside fold03 Q-scaler training folds"}
