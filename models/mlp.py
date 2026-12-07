"""MLP implementations for two-lead ECG (648 flattened samples -> 128 -> 64 -> C).

Includes:
- `build_mlp`: scikit-learn `MLPClassifier` matching `experiments/50_classical_twolead_controlled.py`.
- `MLP1D`: exact architecture-equivalent PyTorch module (`648 -> 128 -> 64 -> C`, ReLU)
  for strict runtime, optimizer, early-stopping, and weights-only size parity against
  the other PyTorch deep-learning models (2D-CNN, InceptionTime, ResNet18-1D, BiLSTM).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from sklearn.neural_network import MLPClassifier


def build_mlp(seed: int = 42, max_iter: int = 60) -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=max_iter,
        early_stopping=False,
        random_state=seed,
    )


class MLP1D(nn.Module):
    """Exact weight-equivalent PyTorch MLP (648 -> 128 -> 64 -> num_classes).

    For (2, 324) inputs:
      - binary (`num_classes=2`, softmax head): 91,458 trainable parameters
        (vs. 91,393 for sklearn single-logit sigmoid output).
      - three-class (`num_classes=3`): 91,523 trainable parameters (exact match
        to sklearn MLPClassifier).
    Supports optional auxiliary RR-interval feature fusion (`rr_dim > 0`).
    """

    def __init__(
        self,
        in_features: int = 648,
        hidden_dims: tuple[int, int] = (128, 64),
        num_classes: int = 3,
        dropout: float = 0.0,
        rr_dim: int = 0,
    ) -> None:
        super().__init__()
        self.rr_dim = rr_dim
        h1, h2 = hidden_dims
        layers: list[nn.Module] = [
            nn.Linear(in_features + rr_dim, h1),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.extend([
            nn.Linear(h1, h2),
            nn.ReLU(inplace=True),
        ])
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(h2, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(
        self, x: torch.Tensor, rr: torch.Tensor | None = None
    ) -> torch.Tensor:
        flat = x.reshape(x.shape[0], -1)
        if self.rr_dim > 0 and rr is not None:
            flat = torch.cat([flat, rr], dim=1)
        return self.net(flat)
