import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

try:
    import torch
except ModuleNotFoundError:
    torch = None

from workflow.experiment_splits import DateRange, TemporalSplit
from workflow.standardize_lstm_data import FoldDataProcessor, fit_and_save_fold_scalers


@unittest.skipIf(torch is None, "PyTorch is not installed")
class LSTMPipelineTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.root = Path(self.temporary.name)
        self.data_dir = self.root / "sourceData"
        self.scalers_dir = self.root / "scalers"
        self.runs_dir = self.root / "runs"
        self.data_dir.mkdir()
        dates = pd.date_range("1999-12-28", periods=16, freq="D")
        folds = []
        for fold in range(1, 11):
            basin_id = f"{fold:08d}"
            x = np.arange(len(dates), dtype=float) + fold
            data = {
                "date": dates,
                "prcp": x,
                "tmax": x + 2,
                "tmin": x - 2,
                "tmean": x + 0.5,
                "srad": x,
                "swe": x,
                "dayl": x,
                "vp": x,
                "Q": 0.4 * x + np.sin(x),
            }
            data["area_gages2"] = np.full(len(dates), 100 + fold)
            for index in range(1, 27):
                data[f"static_{index:02d}"] = np.full(len(dates), fold + index)
            pd.DataFrame(data).to_csv(self.data_dir / f"{basin_id}.csv", index=False)
            folds.append({"basin_id": basin_id, "fold": fold})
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
        self.processor = FoldDataProcessor(
            self.data_dir, self.folds_file, self.scalers_dir, self.split
        )

    def tearDown(self):
        self.temporary.cleanup()

    def args(self):
        return SimpleNamespace(
            fold=1,
            hidden_size=8,
            dropout=0.0,
            sequence_length=3,
            lead_days=0,
            calibration_max_epochs=2,
            fixed_epochs=None,
            initial_lr=1e-3,
            batch_size=8,
            num_workers=0,
            seed=7,
            device="cpu",
            data_dir=self.data_dir,
            folds_file=self.folds_file,
            scalers_dir=self.scalers_dir,
            runs_dir=self.runs_dir,
            smoke_train_basins=2,
            smoke_local_basins=1,
            smoke_epochs=2,
            test_selection_epochs=2,
            resume=False,
        )

    def test_model_dimensions(self):
        from workflow.lstm_dataset import BasinWindowDataset

        regional = BasinWindowDataset(
            self.processor, ["00000001"], "regional", "test", 3, regional_fold=1
        )
        self.assertEqual(regional[0]["dynamic"].shape, (3, 2))
        self.assertEqual(regional[0]["static"].shape, (27,))

    def test_smoke_uses_fixed_strategy_then_writes_final_checkpoint(self):
        from workflow.run_lstm import run_local, run_regional

        args = self.args()
        regional = run_regional(self.processor, 1, args, smoke=True)
        local = run_local(self.processor, ["00000001"], args, smoke=True)[0]
        for final_path in (regional, local):
            self.assertEqual(final_path.name, "final_model.pt")
            self.assertTrue(final_path.is_file())
            self.assertTrue((final_path.parent / "training_log.csv").is_file())
            self.assertTrue((final_path.parent / "test_predictions.csv").is_file())
            self.assertTrue((final_path.parent / "shap_interface_check.json").is_file())
            checkpoint = torch.load(final_path, map_location="cpu", weights_only=False)
            self.assertNotIn("best_validation_NSE", checkpoint)
            self.assertFalse(checkpoint["run_metadata"]["test_used_for_selection"])
            self.assertEqual(checkpoint["epoch"], 2)
            self.assertEqual(
                checkpoint["run_metadata"]["training_strategy_id"],
                "kratzert2019_fixed30_step_lr",
            )

    def test_resume_recreates_test_outputs_without_retraining(self):
        from workflow.run_lstm import run_regional

        args = self.args()
        final_path = run_regional(self.processor, 1, args, smoke=True)
        checkpoint_before = final_path.read_bytes()
        (final_path.parent / "test_summary.json").unlink()
        args.resume = True

        resumed_path = run_regional(self.processor, 1, args, smoke=True)

        self.assertEqual(resumed_path.read_bytes(), checkpoint_before)
        self.assertTrue((final_path.parent / "test_summary.json").is_file())

    def test_kratzert_2019_learning_rate_schedule(self):
        from workflow.lstm_training import kratzert2019_lr_for_epoch

        expected = {
            1: 1e-3,
            10: 1e-3,
            11: 5e-4,
            20: 5e-4,
            21: 1e-4,
            30: 1e-4,
        }
        for epoch, learning_rate in expected.items():
            self.assertEqual(kratzert2019_lr_for_epoch(epoch), learning_rate)

    def test_test_selected_run_is_isolated_and_labeled(self):
        from workflow.run_lstm import run_regional_test_selection

        final_path = run_regional_test_selection(self.processor, 1, self.args())
        self.assertEqual(final_path.name, "final_model.pt")
        self.assertIn("test_selected", final_path.parts)
        checkpoint = torch.load(final_path, map_location="cpu", weights_only=False)
        self.assertTrue(checkpoint["run_metadata"]["test_used_for_selection"])
        self.assertTrue((final_path.parent / "test_epoch_curve.csv").is_file())
        self.assertTrue((final_path.parent / "selected_epoch.json").is_file())
        self.assertTrue((final_path.parent / "test_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
