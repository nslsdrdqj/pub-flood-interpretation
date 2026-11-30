"""Artificial software fixtures only; not hydrological results."""
from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from workflow.experiment_splits import get_temporal_split
from workflow.lstm_baseline import ModelConfig, StandardRainfallRunoffLSTM
from workflow.lstm_training import KRATZERT_2019_STRATEGY_ID
from workflow.paired_attribution_core import atomic_csv, atomic_json, sha256
from workflow.state_probe_core import SEEDS, baseline_features, endpoint_table, extract_states
from workflow.unseen_probe_core import (assert_matching_endpoint_tables, map_states, score_points, union_positions,
    unseen_path, validate_unseen, verify_baselines)


def checkpoint_fixture():
    scaler = SimpleNamespace(fold_id=3, training_basins=["00000002"], unseen_basins=["00000001"],
        sequence_length=365, lead_days=0, dynamic_features=["prcp", "tmean"], static_features=[f"s{i}" for i in range(27)],
        target_source_unit="cfs", target_model_unit="mm/day", target_conversion="fixture", eligibility_sha256="same")
    metadata = dict(model_scope="regional", scenario_id="early_to_late", fold_id=3, sequence_length=365, lead_days=0,
        training_basins=scaler.training_basins, unseen_test_basins=scaler.unseen_basins,
        training_strategy_id=KRATZERT_2019_STRATEGY_ID, test_used_for_selection=False,
        temporal_split=get_temporal_split("early_to_late").as_dict(), scaler_path="scaler_fold_03.json", eligibility_sha256="same")
    metadata.update({key: getattr(scaler, key) for key in ("dynamic_features", "static_features", "target_source_unit", "target_model_unit", "target_conversion")})
    return dict(epoch=30, model_config=ModelConfig(2, 27, hidden_size=3).to_dict(), run_metadata=metadata), scaler


class UnseenGuardTests(unittest.TestCase):
    def test_datetime_resolution_only_difference_passes_without_changing_tables(self):
        values = ["1980-10-01T00:00:00.000001", "NaT", "1996-09-01"]
        left = pd.DataFrame({"date": np.array(values, dtype="datetime64[us]"),
                             "window_start_date": np.array(values, dtype="datetime64[ns]"),
                             "position": [364, -1, 728], "status": ["ok", "short_window", "ok"]})
        right = left.copy()
        right["date"] = right.date.astype("datetime64[ns]")
        right["window_start_date"] = right.window_start_date.astype("datetime64[us]")
        before_left, before_right = left.copy(deep=True), right.copy(deep=True)
        for a, b in ((left, right), (right, left)):
            assert_matching_endpoint_tables(a, b, ("date", "window_start_date"))
        pd.testing.assert_frame_equal(left, before_left)
        pd.testing.assert_frame_equal(right, before_right)

    def test_date_mismatch_missing_mask_and_wrong_endpoints_are_still_rejected(self):
        original = pd.DataFrame({"date": pd.to_datetime(["1980-10-01", None, "1996-09-01"]),
                                 "position": [364, -1, 728], "status": ["ok", "short_window", "ok"]})
        for change in ("day", "microsecond", "missing", "position", "status", "row_order"):
            changed = original.copy()
            changed["date"] = changed.date.astype("datetime64[us]")
            if change == "day": changed.loc[0, "date"] += pd.Timedelta(days=1)
            if change == "microsecond": changed.loc[0, "date"] += pd.Timedelta(microseconds=1)
            if change == "missing": changed.loc[1, "date"] = pd.Timestamp("1980-10-01")
            if change == "position": changed.loc[0, "position"] = 365
            if change == "status": changed.loc[0, "status"] = "missing_input_date"
            if change == "row_order": changed = changed.iloc[::-1].reset_index(drop=True)
            with self.subTest(change=change), self.assertRaises(AssertionError):
                assert_matching_endpoint_tables(original, changed, ("date",))
        invalid = original.copy()
        invalid["date"] = ["invalid-date", None, "1996-09-01"]
        with self.assertRaises(ValueError):
            assert_matching_endpoint_tables(original, invalid, ("date",))

    def test_layout_keeps_full_tails_without_false_off_axis_tick_collisions(self):
        from workflow.plot_unseen_mechanism_probe import DIRECTIONS, METHODS, PANELS, ROLES, figure, check_figure
        import matplotlib.pyplot as plt
        rows = []
        for index, (panel, *_) in enumerate(PANELS):
            for scenario in DIRECTIONS:
                for role in ROLES:
                    for method in METHODS:
                        for basin, value in enumerate([.2, 0., -(10.**(index+1)), np.nan]):
                            rows.append(dict(panel=panel, scenario=scenario, role=role,
                                             method=method, basin_id=f"{basin:08d}", value=value))
        frame = pd.DataFrame(rows)
        for signed_log in (True, False):
            fig = figure(frame, signed_log, "ARTIFICIAL SOFTWARE QA ONLY")
            try:
                qa = check_figure(fig, frame)
                self.assertEqual([p["n_points"] for p in qa["panels"]], [36]*6)
            finally:
                plt.close(fig)

    def test_uses_target_fold_not_seen_mapping(self):
        for fold in range(1, 11):
            self.assertEqual(unseen_path(Path("project"), "early_to_late", fold).parent.name, f"fold_{fold:02d}")
        with self.assertRaises(ValueError):
            unseen_path(Path("project"), "early_to_late", 0)

    def test_target_is_certified_unseen(self):
        checkpoint, scaler = checkpoint_fixture()
        self.assertTrue(validate_unseen(checkpoint, "early_to_late", "00000001", 3, scaler)["target_absent_from_training"])

    def test_seen_target_is_rejected(self):
        checkpoint, scaler = checkpoint_fixture()
        with self.assertRaisesRegex(ValueError, "held out"):
            validate_unseen(checkpoint, "early_to_late", "00000002", 3, scaler)

    def test_wrong_fold_or_scaler_reference_rejected(self):
        checkpoint, scaler = checkpoint_fixture()
        with self.assertRaises(ValueError):
            validate_unseen(checkpoint, "early_to_late", "00000001", 4, scaler)
        checkpoint["run_metadata"]["scaler_path"] = "scaler_fold_09.json"
        with self.assertRaises(ValueError):
            validate_unseen(checkpoint, "early_to_late", "00000001", 3, scaler)

    def test_epoch_selection_features_and_units_are_not_relaxed(self):
        for change in ("epoch", "test_selection", "feature", "split", "eligibility"):
            checkpoint, scaler = checkpoint_fixture()
            if change == "epoch": checkpoint["epoch"] = 29
            if change == "test_selection": checkpoint["run_metadata"]["test_used_for_selection"] = True
            if change == "feature": checkpoint["run_metadata"]["dynamic_features"] = ["tmean", "prcp"]
            if change == "split": checkpoint["run_metadata"]["temporal_split"] = {}
            if change == "eligibility": checkpoint["run_metadata"]["eligibility_sha256"] = "unknown"
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_unseen(checkpoint, "early_to_late", "00000001", 3, scaler)

    def test_heldout_membership_is_required_in_both_places(self):
        checkpoint, scaler = checkpoint_fixture()
        scaler.unseen_basins = []
        with self.assertRaises(ValueError):
            validate_unseen(checkpoint, "early_to_late", "00000001", 3, scaler)

    def test_known_fold03_compatibility_keeps_real_target_unseen(self):
        from workflow.standardize_lstm_data import FoldScaler
        from workflow.paired_scaler_compatibility import REFERENCE_DIR, OLD_ELIGIBILITY
        scaler = FoldScaler.load(REFERENCE_DIR / "late_to_early_fold03_after_fix.json")
        basin = next(b for b in scaler.unseen_basins if b != "06291500")
        checkpoint, _ = checkpoint_fixture()
        m = checkpoint["run_metadata"]
        m.update(scenario_id="late_to_early", temporal_split=get_temporal_split("late_to_early").as_dict(),
            training_basins=scaler.training_basins, unseen_test_basins=[b for b in scaler.unseen_basins if b != "06291500"], eligibility_sha256=OLD_ELIGIBILITY)
        m.update({key: getattr(scaler, key) for key in ("dynamic_features", "static_features", "target_source_unit", "target_model_unit", "target_conversion")})
        checked = validate_unseen(checkpoint, "late_to_early", basin, 3, scaler)
        self.assertEqual(checked["eligibility"]["status"], "verified_fold03_06291500_manifest_only_change")
        self.assertNotIn(basin, m["training_basins"])

    def test_union_and_placement_preserve_source_rows(self):
        union = union_positions([364, 370], [370, 380])
        np.testing.assert_array_equal(union, [364, 370, 380])
        c = np.arange(6).reshape(3, 2)
        placed = map_states(union, c, [380, 364], [True, False, True], 3)
        np.testing.assert_array_equal(placed[[0, 2]], c[[2, 0]])
        self.assertTrue(np.isnan(placed[1]).all())
        with self.assertRaises(ValueError): union_positions([363])
        with self.assertRaises(ValueError): union_positions([364.5])
        with self.assertRaises(ValueError): map_states(union, c, [390], [True], 1)

    def test_baseline_and_common_n_must_match(self):
        a = pd.DataFrame(dict(population=["grid"], readout=["B"], mse=[1.], n=[10]))
        verify_baselines(a, a.copy(), ["population"])
        b = a.copy(); b["n"] = 9
        with self.assertRaises(AssertionError): verify_baselines(a, b, ["population"])

    def test_seed_median_and_original_event_threshold(self):
        rows = [dict(basin_id="00000001", readout=name, gain_vs_B=g, n=10) for name, g in
                zip(["B", "B+c", *[f"B+random_{s}" for s in SEEDS], "B+c_mismatched"], [0, .3, .1, .2, .4, -2])]
        result = score_points(pd.DataFrame(rows), ["basin_id"], 10).set_index("method")
        self.assertEqual(result.loc["Random", "value"], .2)
        self.assertEqual(result.loc["Mismatch", "value"], -2)
        rows[2]["gain_vs_B"] = np.nan
        self.assertTrue(np.isnan(score_points(pd.DataFrame(rows), ["basin_id"], 10).set_index("method").loc["Random", "value"]))
        for row in rows: row["n"] = 9
        self.assertTrue(score_points(pd.DataFrame(rows), ["basin_id"], 10).value.isna().all())

    def test_local_replay_must_reproduce_old_scores(self):
        from workflow.run_unseen_mechanism_probe import retain_local
        old = pd.DataFrame([dict(role="local", population="grid", readout="B", n=5, mse=1., gain_vs_B=0.),
                            dict(role="local", population="grid", readout="B+c", n=5, mse=.7, gain_vs_B=.3)])
        new = pd.concat([old, old.assign(role="regional")], ignore_index=True)
        output = retain_local(new, old, ["population", "readout"])
        self.assertEqual(len(output), 4)
        new.loc[new.role.eq("local") & new.readout.eq("B+c"), "mse"] = .9
        with self.assertRaises(AssertionError): retain_local(new, old, ["population", "readout"])

    def test_new_marker_rejects_changed_scope_source_or_file(self):
        from workflow.run_unseen_mechanism_probe import complete, record_complete
        with tempfile.TemporaryDirectory(prefix="unseen_marker_qa_") as temporary:
            directory = Path(temporary)
            atomic_json(directory / "item.json", {"scope": "regional-unseen"})
            record_complete(directory, "done.json", "unseen", "source", ["item.json"])
            self.assertTrue(complete(directory, "done.json", "unseen", "source", ["item.json"]))
            with self.assertRaises(ValueError): complete(directory, "done.json", "seen", "source", ["item.json"])
            with self.assertRaises(ValueError): complete(directory, "done.json", "unseen", "changed", ["item.json"])
            atomic_json(directory / "item.json", {"scope": "changed"})
            with self.assertRaises(ValueError): complete(directory, "done.json", "unseen", "source", ["item.json"])

    def test_physical_wrapper_reproduces_the_frozen_targets_in_both_directions(self):
        from tests.test_aligned_physical_probe import artificial_fixture
        from workflow.aligned_probe_core import TargetFactory
        from workflow.run_aligned_physical_probe import fit_job as original_fit
        from workflow.run_unseen_mechanism_probe import fit_physical
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1), tempfile.TemporaryDirectory(prefix="unseen_physical_qa_") as temporary:
            directory = Path(temporary)
            for scenario in ("early_to_late", "late_to_early"):
                daily, table, values, catalog = artificial_fixture(scenario)
                split = get_temporal_split(scenario)
                factory = TargetFactory(daily, split.train.start)
                reference = pd.DataFrame({t: factory.series(t, split.train.end) for t in ("swe_loss_15d", "antecedent_wetness")})
                atomic_csv(directory / "target_values.csv", reference.rename_axis("date").reset_index())
                values["physical_date_days"] = daily.index.to_numpy(dtype="datetime64[D]").astype(np.int64)
                values["physical_soil"] = daily.soil_0_1m.to_numpy(float)
                from workflow.aligned_probe_core import SWE
                values["physical_swe_log"] = np.log1p(daily[SWE].to_numpy(float))
                meta = {"swe_support_train_only": {"eligible": True}}
                actual = fit_physical(table, values, meta, daily, catalog, scenario, "00000001", directory)[0]
                expected = original_fit(table, values, meta, daily, catalog, "00000001", scenario)[0]
                expected = expected[expected.target.isin(["swe_loss_15d", "antecedent_wetness"])]
                keys = ["target", "role", "population", "event_class", "readout"]
                pd.testing.assert_frame_equal(actual.set_index(keys).sort_index(), expected.set_index(keys).sort_index())

    def test_plot_mapping_does_not_reintroduce_precipitation_recovery_or_seen_labels(self):
        from workflow.plot_unseen_mechanism_probe import ROLES, source_data
        physical, event = [], []
        names = ["B", "B+c", *[f"B+random_{s}" for s in SEEDS], "B+c_mismatched"]
        gains = [0., .3, .1, .2, .4, -2.]
        for scenario in ("early_to_late", "late_to_early"):
            for role in ("regional", "local"):
                common = dict(scenario=scenario, role=role, basin_id="00000001", regional_scope="regional-unseen", n=10)
                for target, cls in [("swe_loss_15d", 1), ("antecedent_wetness", 3)]:
                    for population, event_class in [("grid", 0), ("peaks", cls)]:
                        for name, g in zip(names, gains):
                            physical.append(dict(common, target=target, population=population, event_class=event_class,
                                readout=name, gain_vs_B=g, mse=1-g))
                for population in ("rain_free_all", "rain_free_c2"):
                    for name, g in zip(names, gains):
                        event.append(dict(common, variant="lh7", population=population, readout=name, gain_vs_B=g, mse=1-g))
        frame = source_data(pd.DataFrame(physical), pd.DataFrame(event), 1)
        self.assertEqual(len(frame), 72)
        self.assertEqual(ROLES["regional"], "Regional-unseen")
        self.assertEqual(set(frame.loc[frame.panel.isin(["c", "d"]), "target"]), {"event_runoff_coefficient"})
        wrong = pd.DataFrame(physical); wrong["regional_scope"] = "regional-seen"
        with self.assertRaises(ValueError): source_data(wrong, pd.DataFrame(event), 1)

    def test_real_torch_union_extraction_and_resume_never_use_seen_vectors(self):
        from workflow import run_unseen_mechanism_probe as app
        from workflow.rain_runoff_probe_core import rain_events
        from workflow.run_rain_runoff_probe import state_table
        old_threads = torch.get_num_threads(); torch.set_num_threads(1)
        try:
            dates = pd.date_range("1980-10-01", "1996-10-01")
            n = len(dates)
            dynamic = np.column_stack([np.where(np.arange(n)%40 == 5, 8., 0.), np.sin(np.arange(n)/50)+10]).astype(np.float32)
            daily = pd.DataFrame(dynamic, index=dates, columns=["prcp", "tmean"])
            split, basin = get_temporal_split("early_to_late"), "00000001"
            catalog = pd.DataFrame({"peak_date": ["1996-02-01"], "event_id": ["unit_peak"]})
            grid = endpoint_table(dates, catalog, split)
            rain = state_table(rain_events(daily), dates, split)
            good, positions = grid.status.eq("ok").to_numpy(), grid.loc[grid.status.eq("ok"), "position"].to_numpy(int)
            gr, rp = rain.state_status.eq("ok").to_numpy(), rain.loc[rain.state_status.eq("ok"), "position"].to_numpy(int)
            B = np.full((len(grid), 12), np.nan); B[good] = baseline_features(dynamic, positions, grid.loc[good, "date"])
            Br = np.full((len(rain), 12), np.nan); Br[gr] = baseline_features(dynamic, rp, rain.loc[gr, "pre_date"])
            model = StandardRainfallRunoffLSTM(ModelConfig(2, 27, hidden_size=3)).eval()
            static = np.zeros(27, np.float32)
            replay_dates = pd.to_datetime(["1995-11-01", "1996-03-01", "1996-09-01"])
            _, _, q = extract_states(model, dynamic, static, dates.get_indexer(replay_dates), "cpu")
            replay = [dict(date=d.strftime("%Y-%m-%d"), Q_simulated_mm_day=float(v*2+1)) for d, v in zip(replay_dates, q)]
            scaler = SimpleNamespace(inverse_target=lambda x: x*2+1, dynamic_mean_by_basin={basin: [0., 0.]}, dynamic_std_by_basin={basin: [1., 1.]})
            processor = SimpleNamespace(fold_by_basin={basin: 3}, temporal_split=split, scaler=lambda fold: scaler,
                _prepare=lambda *args, **kwargs: SimpleNamespace(basin_id=basin, dates=dates.to_numpy(dtype="datetime64[D]"), dynamic=dynamic, static=static))
            with tempfile.TemporaryDirectory(prefix="unseen_forward_qa_") as temporary:
                root = Path(temporary)
                args = SimpleNamespace(source_dir=root / "source", event_source=root / "event", device="cpu", batch_size=64)
                old, eroot = app.source_job(args, "source_dir", "early_to_late", basin), app.source_job(args, "event_source", "early_to_late", basin)
                atomic_csv(old / "endpoints.csv", grid); atomic_csv(eroot / "events.csv", rain)
                atomic_json(old / "extraction.json", {"swe_support_train_only": {"eligible": True}})
                local = {"local_"+key: np.full((len(grid), 3), 7., np.float32) for key in ("trained", *[f"random_{s}" for s in SEEDS])}
                event_local = {"local_"+key: np.full((len(rain), 3), 9., np.float32) for key in ("trained", *[f"random_{s}" for s in SEEDS])}
                app.save_npz(old / "states.npz", B=B, input_date_days=np.stack([dates.to_numpy(dtype="datetime64[D]")[p-364:p+1].astype(np.int64) for p in positions]),
                    valid_table_rows=np.flatnonzero(good), regional_trained=np.full((len(grid), 3), -777., np.float32), **local)
                app.save_npz(eroot / "states.npz", Bpre=Br, local_Qpre=np.full(len(rain), 13.), **event_local)
                hashes = {p: sha256(p) for folder in (old, eroot) for p in folder.iterdir()}
                original_read = app.read
                def read_microsecond_dates(path, **kwargs):
                    # Reproduce the computation computer's CSV date resolution
                    # even when this workstation's pandas defaults to ns.
                    frame = original_read(path, **kwargs)
                    for column in kwargs.get("parse_dates", ()):
                        frame[column] = frame[column].astype("datetime64[us]")
                    return frame
                with patch.object(app, "read", side_effect=read_microsecond_dates), patch.object(app, "load_final_model", return_value=(model, {})), patch.object(app, "validate_unseen", return_value={"target_absent_from_training": True}):
                    table, gv, _, rv, meta = app.extract_cache(args, "early_to_late", basin, processor, catalog, replay, root / "new", "stamp", "source")
                self.assertEqual(meta["regional_fold"], 3)
                self.assertFalse(meta["seen_regional_states_reused"])
                np.testing.assert_array_equal(gv["local_trained"], local["local_trained"])
                np.testing.assert_array_equal(rv["local_trained"], event_local["local_trained"])
                c, _, _ = extract_states(model, dynamic, static, positions, "cpu")
                np.testing.assert_allclose(gv["regional_trained"][good], c, atol=1e-6)
                self.assertFalse(np.any(gv["regional_trained"][good] == -777.))
                with patch.object(app, "load_final_model", side_effect=AssertionError("Resume called a model")):
                    resumed = app.extract_cache(args, "early_to_late", basin, processor, catalog, replay, root / "new", "stamp", "source")
                np.testing.assert_array_equal(resumed[3]["regional_Qpre"], rv["regional_Qpre"])
                self.assertEqual(hashes, {p: sha256(p) for p in hashes})
        finally:
            torch.set_num_threads(old_threads)


if __name__ == "__main__":
    unittest.main()
