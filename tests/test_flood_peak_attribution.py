from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from workflow.attribute_flood_peaks import (
    _prediction_tolerance_mm_day,
    _sample_background,
    _stable_seed,
    _validate_background_population,
    expected_gradients,
)


class LinearDynamicModel(nn.Module):
    def __init__(self, weights: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("weights", weights)

    def forward(self, dynamic: torch.Tensor, static=None) -> torch.Tensor:
        return (dynamic * self.weights).sum(dim=(1, 2), keepdim=True)


class FloodPeakAttributionTests(unittest.TestCase):
    def test_prediction_tolerance_handles_backend_roundoff_but_stays_strict(self) -> None:
        self.assertEqual(_prediction_tolerance_mm_day(1.0, 1.00223), 1e-2)
        self.assertAlmostEqual(
            _prediction_tolerance_mm_day(100.0, 100.002), 0.0100002
        )

    def test_background_explanation_rows_stay_inside_train(self) -> None:
        dates = np.arange(
            np.datetime64("2000-01-01"), np.datetime64("2000-01-06")
        ).astype("datetime64[D]")
        prepared = SimpleNamespace(
            dates=dates,
            input_start_indices=np.array([0, 1, 2]),
            input_end_indices=np.array([2, 3, 4]),
            target_indices=np.array([2, 3, 4]),
        )

        class FakeDataset:
            sequence_length = 3
            basins = [prepared]
            basin_ids = ["01000000"]
            _cumulative_counts = [3]

            def __len__(self) -> int:
                return 3

            def __getitem__(self, index: int):
                end = int(prepared.input_end_indices[index])
                return {
                    "dynamic": torch.zeros((3, 2)),
                    "basin_index": torch.tensor(0),
                    "date_days": torch.tensor(dates[end].astype(np.int64)),
                }

        _, manifest = _sample_background(
            FakeDataset(),
            count=10,
            seed=42,
            explanation_length=2,
            train_start="2000-01-03",
            train_end="2000-01-05",
        )
        starts = pd.to_datetime(manifest["source_explanation_start_date"])
        ends = pd.to_datetime(manifest["source_explanation_end_date"])
        self.assertTrue((starts >= pd.Timestamp("2000-01-03")).all())
        self.assertTrue((ends <= pd.Timestamp("2000-01-05")).all())

    def test_expected_gradients_is_complete_for_linear_model(self) -> None:
        weights = torch.tensor([[1.5, -0.5], [2.0, 0.25], [-1.0, 0.75]])
        model = LinearDynamicModel(weights)
        dynamic = torch.tensor([[[2.0, 1.0], [3.0, -1.0], [0.5, 4.0]]])
        backgrounds = torch.tensor(
            [
                [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
                [[1.0, -1.0], [2.0, 1.0], [-1.0, 2.0]],
                [[-2.0, 0.5], [1.0, -2.0], [3.0, -1.0]],
            ]
        )
        result = expected_gradients(
            model=model,
            dynamic=dynamic,
            static=None,
            backgrounds=backgrounds,
            n_samples=17,
            batch_size=5,
            seed=123,
            device=torch.device("cpu"),
        )
        selected = backgrounds[result["sampled_background_indices"]]
        expected = ((dynamic.expand_as(selected) - selected) * weights).mean(dim=0)
        np.testing.assert_allclose(result["attribution"], expected.numpy(), atol=1e-5)
        self.assertLess(abs(float(result["completeness_residual"])), 1e-5)

    def test_recent_window_keeps_older_inputs_fixed(self) -> None:
        weights = torch.tensor([[10.0, -8.0], [2.0, 0.5], [-1.0, 3.0]])
        model = LinearDynamicModel(weights)
        dynamic = torch.tensor([[[9.0, 7.0], [3.0, -1.0], [0.5, 4.0]]])
        backgrounds = torch.tensor(
            [
                [[-99.0, 88.0], [0.0, 0.0], [0.0, 0.0]],
                [[77.0, -66.0], [2.0, 1.0], [-1.0, 2.0]],
            ]
        )
        result = expected_gradients(
            model=model,
            dynamic=dynamic,
            static=None,
            backgrounds=backgrounds,
            n_samples=13,
            batch_size=4,
            seed=321,
            device=torch.device("cpu"),
            explanation_length=2,
        )
        selected = backgrounds[result["sampled_background_indices"], -2:, :]
        expected = (
            (dynamic[:, -2:, :].expand_as(selected) - selected) * weights[-2:]
        ).mean(dim=0)
        self.assertEqual(result["attribution"].shape, (2, 2))
        np.testing.assert_allclose(result["attribution"], expected.numpy(), atol=1e-5)
        self.assertLess(abs(float(result["completeness_residual"])), 1e-5)

    def test_seed_is_stable_and_context_specific(self) -> None:
        first = _stable_seed(42, "regional-unseen", "01073000", "2000-01-01")
        second = _stable_seed(42, "regional-unseen", "01073000", "2000-01-01")
        different = _stable_seed(42, "regional-unseen", "01073000", "2000-01-02")
        self.assertEqual(first, second)
        self.assertNotEqual(first, different)

    def test_unseen_basin_cannot_enter_regional_background(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Held-out basins"):
            _validate_background_population(
                "regional-unseen", ["01073000"], ["01073000", "01142500"]
            )

    def test_local_background_cannot_use_another_basin(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Local background"):
            _validate_background_population(
                "local", ["01073000"], ["01073000", "01142500"]
            )


if __name__ == "__main__":
    unittest.main()
