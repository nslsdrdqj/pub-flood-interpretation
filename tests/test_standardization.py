import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from workflow.experiment_splits import DateRange, TEMPORAL_EXPERIMENTS, TemporalSplit, regional_basin_usage
from workflow.standardize_lstm_data import (
    CFS_TO_MM_DAY_PER_KM2,
    FoldDataProcessor,
    FoldScaler,
    fit_and_save_fold_scalers,
    read_basin_frame,
)


def make_frame(fold: int, dates: pd.DatetimeIndex) -> pd.DataFrame:
    values = np.arange(len(dates), dtype=float)
    data = {
        "date": dates,
        "prcp": values + fold * 10,
        "tmax": values + 100,
        "tmin": values - 100,
        "tmean": values * 2 + fold * 20,
        "srad": values,
        "swe": values,
        "dayl": values,
        "vp": values,
        "Q": values + fold,
    }
    data["area_gages2"] = np.full(len(dates), fold * 10)
    for index in range(1, 27):
        data[f"static_{index:02d}"] = np.full(len(dates), fold * 10 + index)
    return pd.DataFrame(data)


class StandardizationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.root = Path(self.temporary.name)
        self.data_dir = self.root / "sourceData"
        self.scalers_dir = self.root / "scalers"
        self.data_dir.mkdir()
        self.dates = pd.date_range("1999-12-28", periods=16, freq="D")
        folds = []
        for fold in range(1, 11):
            basin_id = f"{fold:08d}"
            frame = make_frame(fold, self.dates)
            if fold == 1:
                frame = frame.drop(index=[2, 6]).reset_index(drop=True)
                frame.loc[
                    frame["date"].between("2000-01-07", "2000-01-08"), "Q"
                ] = np.nan
                frame.loc[frame["date"] == pd.Timestamp("2000-01-10"), "Q"] = -999.0
            frame.to_csv(self.data_dir / f"{basin_id}.csv", index=False)
            folds.append({"basin_id": basin_id, "fold": fold})
        extra = make_frame(999, self.dates)
        extra.to_csv(self.data_dir / "00000011.csv", index=False)
        self.folds_file = self.root / "folds.csv"
        pd.DataFrame(folds).to_csv(self.folds_file, index=False)
        self.split = TemporalSplit(
            scenario_id="unit",
            train=DateRange("2000-01-01", "2000-01-08"),
            epoch_train=DateRange("2000-01-01", "2000-01-06"),
            epoch_selection=DateRange("2000-01-07", "2000-01-08"),
            test=DateRange("2000-01-09", "2000-01-12"),
        )
        fit_and_save_fold_scalers(
            self.data_dir,
            self.folds_file,
            self.scalers_dir,
            self.split,
            requested_folds=[1],
            sequence_length=3,
        )
        self.scaler_path = self.scalers_dir / "unit" / "scaler_fold_01.json"
        self.scaler = FoldScaler.load(self.scaler_path)
        self.processor = FoldDataProcessor(
            self.data_dir, self.folds_file, self.scalers_dir, self.split
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_only_prcp_and_tmean_are_dynamic(self):
        self.assertEqual(self.scaler.dynamic_features, ["prcp", "tmean"])
        self.assertEqual(len(self.scaler.static_features), 27)

    def test_dynamic_is_fitted_per_basin_on_full_train_period(self):
        basin_id = "00000001"
        source = pd.read_csv(self.data_dir / f"{basin_id}.csv")
        training = source.loc[source["date"].between("2000-01-01", "2000-01-08")]
        np.testing.assert_allclose(
            self.scaler.dynamic_mean_by_basin[basin_id],
            training[["prcp", "tmean"]].mean().to_numpy(),
        )
        transformed = self.processor.local(basin_id, "train", 3)
        mask = pd.DatetimeIndex(transformed.dates).to_series(index=None).between(
            "2000-01-01", "2000-01-08"
        ).to_numpy()
        np.testing.assert_allclose(transformed.dynamic[mask].mean(axis=0), 0.0, atol=1e-6)
        np.testing.assert_allclose(transformed.dynamic[mask].std(axis=0), 1.0, atol=1e-6)

    def test_static_scaler_includes_unseen_fold(self):
        expected = np.mean([fold * 10 for fold in range(1, 11)])
        self.assertAlmostEqual(self.scaler.static_mean[0], expected)
        self.assertNotIn("00000001", self.scaler.training_basins)
        self.assertEqual(self.scaler.unseen_basins, ["00000001"])

    def test_q_scaler_excludes_unseen_fold_and_test_dates(self):
        values = []
        for fold in range(2, 11):
            frame = pd.read_csv(self.data_dir / f"{fold:08d}.csv")
            q_cfs = frame.loc[
                frame["date"].between("2000-01-01", "2000-01-08"), "Q"
            ]
            values.extend(q_cfs * CFS_TO_MM_DAY_PER_KM2 / (fold * 10))
        self.assertAlmostEqual(self.scaler.target_mean, float(np.mean(values)))

    def test_q_is_converted_to_mm_day_and_negative_sentinel_is_missing(self):
        source = pd.read_csv(self.data_dir / "00000001.csv")
        converted = read_basin_frame(
            self.data_dir / "00000001.csv", self.scaler.source_columns
        )
        valid_index = source.index[source["Q"] >= 0][0]
        self.assertAlmostEqual(
            converted.loc[valid_index, "Q"],
            source.loc[valid_index, "Q"] * CFS_TO_MM_DAY_PER_KM2 / 10.0,
        )
        negative_index = source.index[source["Q"] < 0][0]
        self.assertTrue(np.isnan(converted.loc[negative_index, "Q"]))
        self.assertEqual(self.scaler.target_source_unit, "ft3/s")
        self.assertEqual(self.scaler.target_model_unit, "mm/day")

    def test_negative_q_audit_counts_periods(self):
        eligibility = pd.read_csv(
            self.scaler_path.parent / self.scaler.eligibility_file,
            dtype={"basin_id": str},
        )
        basin = eligibility.loc[eligibility["basin_id"].str.zfill(8) == "00000001"].iloc[0]
        self.assertEqual(int(basin["negative_q_rows_total"]), 1)
        self.assertEqual(int(basin["negative_q_rows_train"]), 0)
        self.assertEqual(int(basin["negative_q_rows_test"]), 1)

    def test_missing_legacy_epoch_selection_does_not_exclude_basin(self):
        eligibility = pd.read_csv(
            self.scaler_path.parent / self.scaler.eligibility_file,
            dtype={"basin_id": str},
        )
        basin = eligibility.loc[
            eligibility["basin_id"].str.zfill(8) == "00000001"
        ].iloc[0]
        self.assertEqual(int(basin["epoch_selection_valid_targets"]), 0)
        self.assertTrue(bool(basin["eligible"]))
        self.assertNotIn("no_epoch_selection_window", str(basin["exclusion_reason"]))

    def test_local_and_regional_share_dynamic_and_q_scaler(self):
        regional = self.processor.regional("00000001", 1, "test", 3)
        local = self.processor.local("00000001", "test", 3)
        np.testing.assert_array_equal(regional.dynamic, local.dynamic)
        np.testing.assert_array_equal(regional.target, local.target)
        self.assertIsNotNone(regional.static)
        self.assertIsNone(local.static)

    def test_regional_seen_test_is_explicit_and_limited_to_training_basins(self):
        with self.assertRaises(ValueError):
            self.processor.for_split("00000002", "regional", "test", 3, regional_fold=1)
        prepared = self.processor.for_split(
            "00000002",
            "regional",
            "test",
            3,
            regional_fold=1,
            regional_seen_test=True,
        )
        self.assertGreater(len(prepared.target_indices), 0)
        with self.assertRaises(ValueError):
            self.processor.for_split(
                "00000001",
                "regional",
                "test",
                3,
                regional_fold=1,
                regional_seen_test=True,
            )
        with self.assertRaises(ValueError):
            self.processor.for_split(
                "00000002",
                "regional",
                "train",
                3,
                regional_fold=1,
                regional_seen_test=True,
            )

    def test_missing_calendar_dates_are_compressed(self):
        prepared = self.processor.local("00000001", "train", 3)
        self.assertGreater(len(prepared.target_indices), 0)
        first = prepared.target_indices[0]
        start = prepared.input_start_indices[0]
        window_dates = prepared.dates[start : first + 1]
        differences = np.diff(window_dates.astype("datetime64[D]").astype(int))
        self.assertTrue(np.any(differences > 1))

    def test_epoch_train_target_mask_uses_writable_arrays(self):
        prepared = self.processor.regional("00000002", 1, "epoch_train", 3)
        dates = pd.DatetimeIndex(prepared.dates)
        outside = ~dates.to_series(index=None).between(
            self.split.epoch_train.start, self.split.epoch_train.end
        ).to_numpy()
        self.assertTrue(prepared.raw_target.flags.writeable)
        self.assertTrue(prepared.target.flags.writeable)
        self.assertTrue(np.isnan(prepared.raw_target[outside]).all())
        self.assertTrue(np.isnan(prepared.target[outside]).all())


class ExperimentSplitTest(unittest.TestCase):
    def test_reciprocal_hydrologic_year_periods(self):
        early = TEMPORAL_EXPERIMENTS["early_to_late"]
        late = TEMPORAL_EXPERIMENTS["late_to_early"]
        self.assertEqual((early.train.start, early.train.end), ("1980-10-01", "1995-09-30"))
        self.assertEqual((early.test.start, early.test.end), ("1995-10-01", "2010-09-30"))
        self.assertEqual((late.train.start, late.train.end), (early.test.start, early.test.end))
        self.assertEqual((late.test.start, late.test.end), (early.train.start, early.train.end))
        self.assertEqual(early.epoch_selection.start, "1994-10-01")
        self.assertEqual(late.epoch_selection.start, "2009-10-01")

    def test_spatial_split_has_no_validation_group(self):
        usage = regional_basin_usage({"a": 1, "b": 2, "c": 2}, 1)
        self.assertEqual(usage, {"train": ["b", "c"], "test": ["a"]})


if __name__ == "__main__":
    unittest.main()
