"""Check the public tables and classification interfaces without LSTM checkpoints."""
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from analysis.stage03_flood_classification import classify_remaining_mixed_events as mixed
from analysis.stage03_flood_classification.plot_process_reclassified_event_clouds import (
    build_reclassification,
)
from analysis.stage05_physical_benchmark.run_benchmark import comparison_table
from reproduce import DATA, paired_gains


class ReproductionTests(unittest.TestCase):
    def test_classification_from_directories_and_archives(self):
        events = pd.read_csv(DATA.parent / "flood_events.csv")
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for folder, filename, column in (
                ("swe", "mixed_events_swe_screening.csv", "swe_screen_category"),
                ("mixed", "remaining_mixed_event_diagnostics.csv", "remaining_mechanism_category"),
            ):
                path = Path(tmp) / folder
                path.mkdir()
                events[["event_id", column]].dropna().to_csv(path / filename, index=False)
                with ZipFile(path.with_suffix(".zip"), "w") as archive:
                    archive.write(path / filename, filename)
                paths.append(path)
            for suffix in ("", ".zip"):
                actual = build_reclassification(
                    events[["event_id", "cluster"]], *(p.with_suffix(suffix) for p in paths))
                pd.testing.assert_series_equal(actual.new_class, events.new_class)

    def test_optional_deep_soil_layer(self):
        dates = pd.date_range("2000-01-01", periods=40)
        daily = pd.DataFrame({"date": dates, mixed.TEMPERATURE_COLUMN: 4.,
                              mixed.PRECIPITATION_COLUMN: np.arange(40.)})
        for column in mixed.SOIL_COLUMNS[:3]:
            daily[column] = np.linspace(.1, .4, len(dates))
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "camels_01022500.csv"
            def classify(data):
                data.to_csv(file, index=False)
                source, _ = mixed.read_basin_csv(file)
                features = mixed.prepare_daily_features(source, .9, -1., 1.)
                features["swe_screen_category"] = "no_clear_snow_influence"
                return mixed.classify_events(features, **mixed.SENSITIVITY_RULES["primary"])

            three = classify(daily)
            self.assertGreater(three.diagnostic_eligible.sum(), 0)
            self.assertEqual(mixed.basin_file_index(Path(tmp), {"01022500"})["01022500"], file)
            daily[mixed.SOIL_COLUMNS[3]] = .2
            pd.testing.assert_frame_equal(three, classify(daily))
            with self.assertRaisesRegex(ValueError, "layer_3"):
                classify(daily.drop(columns=mixed.SOIL_COLUMNS[2]))

    def test_event_reference_rows(self):
        events = pd.read_csv(DATA / "benchmark/events.csv")
        for column, matches in (("original_class", 19030), ("new_class", 21666)):
            table = comparison_table(events, column)
            self.assertEqual(table.sum(axis=1).tolist(), [3840, 19188, 12409])
            self.assertEqual(np.trace(table), matches)

    def test_paired_gains(self):
        scores = pd.read_csv(DATA / "state_probes/source_data.csv", dtype={"basin_id": str})
        summary = paired_gains(scores)
        regional = summary[summary.role == "regional"].set_index("panel")
        for panel, wins, pairs in (("b", 492, 568), ("d", 372, 679)):
            self.assertEqual(regional.at[panel, "n_trained_better"], wins)
            self.assertEqual(regional.at[panel, "n_pairs"], pairs)
        np.testing.assert_allclose(regional.loc[list("abcd"), "median_delta_G"],
                                   [.133, .401, .072, .043], atol=.0005)

    def test_supplementary_tables(self):
        overlap = pd.read_csv(DATA / "dtw/cluster_overlap.csv", index_col=0)
        events = pd.read_csv(DATA.parent / "flood_events.csv")
        self.assertEqual(overlap.sum().tolist(), events.groupby("cluster").size().tolist())
        self.assertEqual(overlap.loc[1, "k4_cluster_4"], 4323)
        scores = pd.read_csv(DATA / "dtw/silhouette.csv")
        self.assertEqual(len(scores), 8)
        best = scores.loc[scores.silhouette_score_dtw.idxmax()]
        self.assertEqual(best.merged_k4_clusters, "C1+C3")
        self.assertAlmostEqual(best.silhouette_score_dtw, .322, places=3)


if __name__ == "__main__":
    unittest.main()
