#!/usr/bin/env python3
"""Window datasets backed by the leakage-safe fold data processor."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from workflow.standardize_lstm_data import FoldDataProcessor, PreparedBasin


@dataclass(frozen=True)
class DatasetDescription:
    model_scope: str
    split_name: str
    sequence_length: int
    lead_days: int
    basin_ids: List[str]
    dynamic_features: List[str]
    static_features: List[str]
    sample_count: int


class BasinWindowDataset(Dataset):
    """Map valid target dates to fixed-length input windows without copying them."""

    def __init__(
        self,
        processor: FoldDataProcessor,
        basin_ids: Sequence[str],
        model_scope: str,
        split_name: str,
        sequence_length: int = 365,
        regional_fold: Optional[int] = None,
        lead_days: int = 0,
        regional_seen_test: bool = False,
    ) -> None:
        if not basin_ids:
            raise ValueError("At least one basin is required")
        self.model_scope = model_scope
        self.split_name = split_name
        self.sequence_length = sequence_length
        self.lead_days = lead_days
        self.regional_fold = regional_fold
        self.basins: List[PreparedBasin] = []
        self.basin_ids: List[str] = []
        self._cumulative_counts: List[int] = []

        total = 0
        for raw_basin_id in basin_ids:
            basin_id = str(raw_basin_id).zfill(8)
            prepared = processor.for_split(
                basin_id=basin_id,
                model_scope=model_scope,
                split_name=split_name,
                sequence_length=sequence_length,
                regional_fold=regional_fold,
                lead_days=lead_days,
                regional_seen_test=regional_seen_test,
            )
            if len(prepared.target_indices) == 0:
                continue
            self.basins.append(prepared)
            self.basin_ids.append(basin_id)
            total += len(prepared.target_indices)
            self._cumulative_counts.append(total)

        if not self.basins:
            raise ValueError("No valid samples were found")
        self.dynamic_features = list(self.basins[0].dynamic_features)
        self.static_features = list(self.basins[0].static_features)
        for basin in self.basins[1:]:
            if basin.dynamic_features != self.dynamic_features:
                raise ValueError("Dynamic feature order differs between basins")
            if basin.static_features != self.static_features:
                raise ValueError("Static feature order differs between basins")

    def __len__(self) -> int:
        return self._cumulative_counts[-1]

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        basin_index = bisect_right(self._cumulative_counts, index)
        basin_offset = 0 if basin_index == 0 else self._cumulative_counts[basin_index - 1]
        sample_index = index - basin_offset
        basin = self.basins[basin_index]
        start = int(basin.input_start_indices[sample_index])
        end = int(basin.input_end_indices[sample_index]) + 1
        target_index = int(basin.target_indices[sample_index])
        dynamic = basin.dynamic[start:end]
        if len(dynamic) != self.sequence_length:
            raise RuntimeError("Prepared input window has an unexpected length")
        static = (
            basin.static
            if basin.static is not None
            else np.empty((0,), dtype=np.float32)
        )
        date_days = basin.dates[target_index].astype("datetime64[D]").astype(np.int64)
        return {
            "dynamic": torch.from_numpy(dynamic),
            "static": torch.from_numpy(static),
            "target": torch.tensor([basin.target[target_index]], dtype=torch.float32),
            "basin_index": torch.tensor(basin_index, dtype=torch.int64),
            "date_days": torch.tensor(date_days, dtype=torch.int64),
        }

    def describe(self) -> DatasetDescription:
        return DatasetDescription(
            model_scope=self.model_scope,
            split_name=self.split_name,
            sequence_length=self.sequence_length,
            lead_days=self.lead_days,
            basin_ids=list(self.basin_ids),
            dynamic_features=list(self.dynamic_features),
            static_features=list(self.static_features),
            sample_count=len(self),
        )
