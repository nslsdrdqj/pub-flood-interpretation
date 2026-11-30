"""Artificial software fixtures only; these are NOT new research results."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from workflow import aligned_probe_core as core
from workflow import run_aligned_physical_probe as app
from workflow.experiment_splits import get_temporal_split
from workflow.state_probe_core import baseline_features, endpoint_table, fit_task


def artificial_fixture(scenario="early_to_late"):
    rng = np.random.default_rng(4617)
    dates = pd.date_range("1979-01-01", "2011-12-31")
    temp = 3+12*np.sin(np.arange(len(dates))*2*np.pi/365.25)+rng.normal(0, 3, len(dates))
    precip = rng.gamma(1.2, 4, len(dates))*(rng.random(len(dates)) < .4)
    swe, soil = np.zeros(len(dates)), np.full(len(dates), .3)
    for i in range(1, len(dates)):
        swe[i] = max(0, swe[i-1]+precip[i]*(temp[i] < 0)-max(temp[i], 0)*1.4)
        soil[i] = np.clip(.98*soil[i-1]+.004+precip[i]*.004+rng.normal(0, .004), .05, .85)
    daily = pd.DataFrame({core.SWE: swe, core.TEMP: temp, core.PRECIP: precip}, index=dates)
    for i, name in enumerate(core.SOIL):
        daily[name] = np.clip(soil+(.02-i*.02), 0, 1)
    daily["soil_0_1m"] = daily[core.SOIL].to_numpy() @ np.array([.07, .21, .72])
    split = get_temporal_split(scenario)
    year = 1996 if scenario == "early_to_late" else 1981
    event_dates = pd.to_datetime([f"{year+i}-03-20" for i in range(6)])
    events = pd.DataFrame({"peak_date": event_dates.strftime("%Y-%m-%d"), "new_class": [1, 1, 2, 2, 3, 3]})
    events["event_id"] = scenario+"|00000001|"+events.peak_date
    table = endpoint_table(dates, events, split)
    good = table.status.eq("ok").to_numpy()
    positions = table.loc[good, "position"].to_numpy(int)
    raw = daily[[core.PRECIP, core.TEMP]].to_numpy()
    values = {"B": np.full((len(table), 12), np.nan)}
    values["B"][good] = baseline_features(raw, positions, table.loc[good, "date"])
    for role in app.ROLES:
        for version in ["trained", *[f"random_{s}" for s in app.SEEDS]]:
            state = np.full((len(table), 3), np.nan)
            state[good] = np.column_stack([precip[positions], soil[positions], np.log1p(swe[positions])]) if version == "trained" else rng.normal(size=(good.sum(), 3))
            values[role+"_"+version] = state
    return daily, table, values, events


class TargetDefinitionTests(unittest.TestCase):
    def test_SWE_loss_is_positive_only_and_temperature_filter_is_retained(self):
        dates = pd.date_range("2001-01-01", periods=15)
        swe = np.r_[100., 90., 95., 80., np.full(11, 80.)]
        daily = pd.DataFrame({core.SWE: swe, core.TEMP: 1., core.PRECIP: 0.}, index=dates)
        self.assertEqual(core.swe_loss_series(daily).iloc[-1], 25.)
        daily.loc[dates[1], core.TEMP] = 0.
        self.assertEqual(core.swe_loss_series(daily).iloc[-1], 15.)
        self.assertNotIn("Warm", core.LABELS["swe_loss_15d"])

    def test_SWE_window_does_not_borrow_the_sixteenth_date(self):
        dates = pd.date_range("2001-01-01", periods=16)
        daily = pd.DataFrame({core.SWE: [100., *([20.]*15)], core.TEMP: 2., core.PRECIP: 0.}, index=dates)
        self.assertEqual(core.swe_loss_series(daily).iloc[14], 80.)
        self.assertEqual(core.swe_loss_series(daily).iloc[15], 0.)

    def test_SWE_missing_day_never_becomes_a_multiday_drop(self):
        dates = pd.date_range("2001-01-01", periods=15)
        swe = np.r_[100., np.nan, np.full(13, 80.)]
        daily = pd.DataFrame({core.SWE: swe, core.TEMP: 1., core.PRECIP: 0.}, index=dates)
        self.assertEqual(core.swe_loss_series(daily).iloc[-1], 0.)
        daily.loc[dates[4], core.PRECIP] = np.nan
        self.assertTrue(np.isnan(core.swe_loss_series(daily).iloc[-1]))

    def test_previous_seven_days_exclude_endpoint_and_use_original_weights(self):
        dates = pd.date_range("2001-01-01", periods=10)
        daily = pd.DataFrame({name: .1*(i+1) for i, name in enumerate(core.SOIL)}, index=dates)
        daily["soil_0_1m"] = daily[core.SOIL].to_numpy() @ np.array([.07, .21, .72])
        components = core.antecedent_components(daily)
        self.assertAlmostEqual(components.surface.iloc[7], .1)
        self.assertAlmostEqual(components.root_zone.iloc[7], .07*.1+.21*.2+.72*.3)
        daily.loc[dates[7], [core.SOIL[0], "soil_0_1m"]] = .99
        pd.testing.assert_series_equal(components.iloc[7], core.antecedent_components(daily).iloc[7])

    def test_percentiles_match_original_average_ranks_inside_reference(self):
        dates = pd.date_range("2001-01-01", periods=40)
        values = pd.Series(np.arange(40) % 7, index=dates, dtype=float)
        actual = core.monthly_train_cdf(values, dates[0], dates[-1], minimum_count=1)
        expected = values.groupby(values.index.month).rank(method="average", pct=True)
        pd.testing.assert_series_equal(actual, expected)

    def test_future_soil_values_cannot_change_an_earlier_CV_reference(self):
        daily, _, _, _ = artificial_fixture()
        factory = core.TargetFactory(daily, "1980-10-01")
        old = factory.series("antecedent_wetness", "1986-09-30")
        changed = daily.copy()
        changed.loc["1986-10-01":, core.SOIL+["soil_0_1m"]] = .99
        new = core.TargetFactory(changed, "1980-10-01").series("antecedent_wetness", "1986-09-30")
        pd.testing.assert_series_equal(old.loc[:"1986-09-30"], new.loc[:"1986-09-30"])
        self.assertFalse(old.loc["1986-10-10":].equals(new.loc["1986-10-10":]))

    def test_pretrain_physical_values_cannot_leak_into_initial_train_targets(self):
        daily, _, _, _ = artificial_fixture("late_to_early")
        factory = core.TargetFactory(daily, "1995-10-01")
        self.assertTrue(factory.loss.loc["1995-10-01":"1995-10-14"].isna().all())
        self.assertTrue(factory.components.loc["1995-10-01":"1995-10-07"].isna().all().all())

    def test_reader_masks_invalid_values_and_materializes_missing_dates(self):
        dates = pd.to_datetime(["2001-01-01", "2001-01-03"])
        frame = pd.DataFrame({"date": dates, core.SWE: [10., -1.], core.TEMP: [1., 2.], core.PRECIP: [3., -2.]})
        for name in core.SOIL:
            frame[name] = [.3, 2.]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"test.csv"
            frame.to_csv(path, index=False)
            daily, qa = core.read_caravan(path)
        self.assertEqual(len(daily), 3)
        self.assertTrue(daily.iloc[1].isna().all())
        self.assertTrue(np.isnan(daily[core.SWE].iloc[-1]))
        self.assertTrue(np.isnan(daily.soil_0_1m.iloc[-1]))
        self.assertEqual(qa[core.PRECIP], 1)

    def test_vectorized_SWE_series_replays_the_original_screening_function(self):
        try:
            from analysis.stage03_flood_classification.screen_mixed_swe_events import window_metrics
        except ImportError:
            self.skipTest("Original screening source is not required for the portable package")
        daily, _, _, _ = artificial_fixture()
        series = core.swe_loss_series(daily)
        for date in daily.index[200:900:17]:
            expected = window_metrics(daily, date, 15, -1., 1., 0.)
            if expected["coverage"] >= .9 and expected["valid_swe_pairs"] >= 12:
                self.assertAlmostEqual(series.loc[date], expected["swe_loss_warm_mm"], places=9)


class FittingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.daily, cls.table, cls.values, cls.events = artificial_fixture()

    def test_ported_raw_precipitation_fit_reproduces_the_frozen_core(self):
        split = get_temporal_split("early_to_late")
        factory = core.TargetFactory(self.daily, split.train.start)
        features = app.feature_sets(self.values, "regional")
        with threadpool_limits(limits=1):
            actual = core.fit_aligned_task(self.table, features, factory, "precip_caravan_day", split.train.start, split.train.end)
            expected = fit_task(self.table, self.daily[core.PRECIP], features, split.train.start, split.train.end, "anomaly")
        np.testing.assert_array_equal(actual[0], expected[0])
        for name in app.METHODS:
            np.testing.assert_array_equal(actual[1][name], expected[1][name])
        pd.testing.assert_frame_equal(pd.DataFrame(actual[2]), pd.DataFrame(expected[2]))

    def test_test_physical_changes_cannot_change_probe_coefficients_in_either_direction(self):
        for scenario in app.SCENARIOS:
            daily, table, values, _ = artificial_fixture(scenario)
            split = get_temporal_split(scenario)
            changed = daily.copy()
            changed.loc[split.test.start:split.test.end, core.SOIL+["soil_0_1m"]] = .99
            first = core.TargetFactory(daily, split.train.start)
            second = core.TargetFactory(changed, split.train.start)
            features = app.feature_sets(values, "regional")
            with threadpool_limits(limits=1):
                old = core.fit_aligned_task(table, features, first, "antecedent_wetness", split.train.start, split.train.end)
                new = core.fit_aligned_task(table, features, second, "antecedent_wetness", split.train.start, split.train.end)
            pd.testing.assert_frame_equal(pd.DataFrame(old[2]), pd.DataFrame(new[2]))
            for name in app.METHODS[:-1]:
                np.testing.assert_array_equal(old[3][name]["coef"], new[3][name]["coef"])
            for row in old[4][:-1]:
                if row["status"] == "ok":
                    self.assertGreater(row["first_validation_start_row"], row["last_fit_row"])

    def test_all_targets_all_classes_all_events_and_snow_ineligibility(self):
        meta = {"swe_support_train_only": {"eligible": False}}
        with threadpool_limits(limits=1):
            result = app.fit_job(self.table, self.values, meta, self.daily, self.events, "00000001", "early_to_late")
        metrics, coverage = result[:2]
        self.assertEqual(len(metrics), 3*2*5*8)
        self.assertEqual(set(metrics.target), set(core.TARGETS))
        snow = metrics[metrics.target.eq("swe_loss_15d")]
        self.assertTrue(snow.gain_vs_B.isna().all())
        for target in core.TARGETS:
            counts = coverage[coverage.target.eq(target) & coverage.role.eq("regional") & coverage.population.eq("peaks")].set_index("event_class")
            self.assertEqual(counts.loc[0, "n_requested"], 6)
            np.testing.assert_array_equal(counts.loc[[1, 2, 3], "n_requested"], [2, 2, 2])
        distribution, _, _ = app.derived_tables(metrics, ["00000001", "00000002"], ["early_to_late"])
        self.assertTrue(distribution[distribution.basin_id.eq("00000002")].value.isna().all())

    def test_layout_has_short_label_two_text_sizes_and_correct_columns(self):
        rows = []
        for target in core.TARGETS:
            for population in ("grid", "peaks"):
                for role in app.ROLES:
                    for method in ("Trained", "Random", "Mismatch"):
                        rows.append(dict(scenario="early_to_late", target=target, population=population,
                            event_class=0, role=role, method=method, basin_id="00000001", value=.2))
        app.configure()
        fig = app.make_figure(pd.DataFrame(rows), "early_to_late")
        self.assertEqual(len(fig.axes), 6)
        for i, ax in enumerate(fig.axes):
            text = " ".join(t.get_text() for t in ax.texts)
            self.assertIn("7-day grid" if i % 2 == 0 else "All flood peaks", text)
            self.assertNotIn("warm", text.lower())
            self.assertTrue(set(t.get_fontsize() for t in ax.texts) <= {7., 9.})
        plt.close(fig)


class PipelineTests(unittest.TestCase):
    def test_read_only_output_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "separate output"):
                app.main(["--source-dir", directory, "--output-dir", directory])

    def test_complete_run_resume_and_corrupt_cache_guard(self):
        from workflow.paired_attribution_core import atomic_csv, atomic_json, fingerprint, sha256
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output, caravan = root/"original", root/"new", root/"caravan"
            source.mkdir(); caravan.mkdir()
            daily, _, _, _ = artificial_fixture()
            physical = caravan/"camels_00000001.csv"
            daily.drop(columns="soil_0_1m").rename_axis("date").reset_index().to_csv(physical, index=False)
            physical_hash = sha256(physical)
            protocol = {"selected_basins": ["00000001"], "physical_swe_unit": "mm",
                        "inputs": {"physical": {"00000001": physical_hash}}}
            config_hash = fingerprint(protocol)
            atomic_json(source/"run_config.json", {"protocol": protocol, "config_hash": config_hash})
            events = []
            original_hashes = {}
            for scenario in app.SCENARIOS:
                _, table, values, own = artificial_fixture(scenario)
                own["scenario"], own["basin_id"] = scenario, "00000001"
                events.append(own)
                location = source/"basins"/scenario/"00000001"
                location.mkdir(parents=True)
                values.update(physical_date_days=daily.index.to_numpy(dtype="datetime64[D]").astype(np.int64),
                              physical_swe_log=np.log1p(daily[core.SWE].to_numpy()),
                              physical_soil=daily.soil_0_1m.to_numpy())
                np.savez(location/"states.npz", **values)
                atomic_csv(location/"endpoints.csv", table)
                atomic_json(location/"extraction.json", {"scenario": scenario, "basin_id": "00000001",
                    "config_hash": config_hash, "swe_support_train_only": {"eligible": True}})
                for name in ["predictions.csv", "readouts.json", "metrics.csv"]:
                    (location/name).write_text("software test placeholder")
                hashes = {name: sha256(location/name) for name in app.SOURCE_FILES}
                atomic_json(location/"complete.json", {"config_hash": config_hash, "files": hashes})
                original_hashes.update({str(location/name): value for name, value in hashes.items()})
            events = pd.concat(events, ignore_index=True)
            atomic_csv(source/"selected_events.csv", events)
            (root / "workflow").mkdir()
            for name in ["workflow/run_aligned_physical_probe.py", "workflow/aligned_probe_core.py", "workflow/run_state_probe_three_targets.py", "workflow/plot_state_probe_results.py"]:
                (root/name).write_text("software fixture")
            arguments = ["--source-dir", str(source), "--output-dir", str(output), "--caravan-dir", str(caravan), "--cpu-threads", "1"]
            with patch.object(app, "ROOT", root), patch.object(app, "validate_config"), patch.object(app, "load_events", return_value=events), patch.object(app, "summarize"):
                self.assertEqual(app.main(arguments), 0)
                self.assertEqual(json.loads((output/"analysis_audit.json").read_text())["completed_job_cache_hits"], 0)
                with patch.object(app, "fit_job", side_effect=AssertionError("Completed jobs must not refit")):
                    self.assertEqual(app.main(arguments), 0)
                    self.assertEqual(json.loads((output/"analysis_audit.json").read_text())["completed_job_cache_hits"], 2)
                    damaged = output/"basins/early_to_late/00000001/metrics.csv"
                    damaged.write_text(damaged.read_text()+"corrupt")
                    with self.assertRaisesRegex(ValueError, "changed"):
                        app.main(arguments)
            self.assertEqual(sha256(physical), physical_hash)
            for path, expected in original_hashes.items():
                self.assertEqual(sha256(Path(path)), expected)


if __name__ == "__main__":
    unittest.main()
