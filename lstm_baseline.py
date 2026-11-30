#!/usr/bin/env python3
"""Minimal standard LSTM baseline for daily rainfall-runoff prediction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    dynamic_input_size: int
    static_input_size: int
    hidden_size: int = 128
    dropout: float = 0.2
    num_layers: int = 1
    output_size: int = 1

    def __post_init__(self) -> None:
        if self.dynamic_input_size <= 0:
            raise ValueError("dynamic_input_size must be positive")
        if self.static_input_size < 0:
            raise ValueError("static_input_size must be nonnegative")
        if self.hidden_size <= 0 or self.num_layers != 1 or self.output_size != 1:
            raise ValueError("This baseline requires one LSTM layer and one output")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def total_input_size(self) -> int:
        return self.dynamic_input_size + self.static_input_size

    def to_dict(self) -> Dict[str, int | float]:
        return asdict(self)


class StandardRainfallRunoffLSTM(nn.Module):
    """Single-layer LSTM, output dropout and a linear sequence-to-value head.

    Regional models repeat the static vector across the sequence and concatenate
    it with the dynamic inputs at every time step. Local models set
    ``static_input_size=0`` and use the identical recurrent cell and head.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.lstm = nn.LSTM(
            input_size=config.total_input_size,
            hidden_size=config.hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.head = nn.Linear(config.hidden_size, 1)

    def forward(
        self, dynamic: torch.Tensor, static: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if dynamic.ndim != 3:
            raise ValueError("dynamic must have shape [batch, sequence, features]")
        if dynamic.shape[-1] != self.config.dynamic_input_size:
            raise ValueError("Dynamic feature count does not match model config")

        if self.config.static_input_size:
            if static is None or static.ndim != 2:
                raise ValueError("Regional model requires static [batch, features]")
            if static.shape[-1] != self.config.static_input_size:
                raise ValueError("Static feature count does not match model config")
            repeated_static = static.unsqueeze(1).expand(-1, dynamic.shape[1], -1)
            model_input = torch.cat((dynamic, repeated_static), dim=-1)
        else:
            model_input = dynamic

        sequence_output, _ = self.lstm(model_input)
        final_hidden = sequence_output[:, -1, :]
        return self.head(self.dropout(final_hidden))


class ShapForwardWrapper(nn.Module):
    """Stable tensor-only forward signature for SHAP explainers.

    cuDNN RNNs cannot backpropagate in evaluation mode. Attribution must keep
    evaluation mode so output dropout stays disabled, therefore this wrapper
    uses PyTorch's non-cuDNN LSTM path only for attribution forward/backward.
    """

    def __init__(self, model: StandardRainfallRunoffLSTM) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, dynamic: torch.Tensor, static: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        with torch.backends.cudnn.flags(enabled=False):
            return self.model(dynamic, static)
