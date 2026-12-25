"""A small LSTM that reads the last few hours of the sensors and scores the risk of a failure.

It sees the raw (scaled) readings and has to find the warning signs itself, where gradient
boosting is handed trailing means and changes ready-made.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class WarningLSTM(nn.Module):
    """One LSTM layer and a linear head; the output is a logit, one per sequence."""

    def __init__(self, n_features: int, hidden: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        last: torch.Tensor = output[:, -1, :]
        logits: torch.Tensor = self.head(self.dropout(last)).squeeze(-1)
        return logits


def train(
    x: np.ndarray,
    y: np.ndarray,
    *,
    seed: int,
    epochs: int = 8,
    batch_size: int = 256,
    learning_rate: float = 2e-3,
    hidden: int = 32,
) -> WarningLSTM:
    """Fit a :class:`WarningLSTM` on sequences ``x`` (samples, steps, features) and labels ``y``.

    The rare positive class is weighted by the ratio of negatives to positives, so that both
    classes count equally in the loss. Everything random is seeded.
    """
    if x.ndim != 3 or len(x) != len(y):
        raise ValueError("x must be (samples, steps, features) with one label per sample")
    positives = float(np.sum(y))
    if positives == 0 or positives == len(y):
        raise ValueError("training needs both classes")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = WarningLSTM(x.shape[2], hidden=hidden)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    weight = torch.tensor((len(y) - positives) / positives, dtype=torch.float32)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=weight)
    inputs = torch.as_tensor(x, dtype=torch.float32)
    targets = torch.as_tensor(y, dtype=torch.float32)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(inputs), generator=generator)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            optimiser.zero_grad()
            loss = loss_function(model(inputs[batch]), targets[batch])
            loss.backward()
            optimiser.step()
    model.eval()
    return model


def predict(model: WarningLSTM, x: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    """The predicted probability of the positive class for each sequence."""
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.as_tensor(x[start : start + batch_size], dtype=torch.float32)
            outputs.append(torch.sigmoid(model(batch)).numpy())
    return np.concatenate(outputs) if outputs else np.empty(0)
