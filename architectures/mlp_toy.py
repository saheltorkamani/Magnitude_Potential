"""
mlp_toy.py
==========
Neural network architectures for toy (Gaussian) classification experiments.

Classes
-------
MLPToyClassifier    – 2-hidden-layer MLP whose widths scale with d and k
MLPToyClassifierV2  – 3-hidden-layer uniform-width MLP (width=64); standard
                      architecture for 2-D toy classification (Mukhoti et al.,
                      "Deep Deterministic Uncertainty", NeurIPS 2023,
                      arXiv:2102.11582, §5.1).
LinearToyClassifier – single linear layer (logistic regression baseline)
"""

import torch.nn as nn


class MLPToyClassifier(nn.Module):
    """
    2-hidden-layer MLP classifier whose hidden widths scale with d and k.

    Architecture: d → h1 → h2 → k
      h1 = max(64, 8 * d)
      h2 = max(32, 4 * k)

    Parameters
    ----------
    d : int – input (ambient) dimension
    k : int – number of classes
    """

    def __init__(self, d: int, k: int):
        super().__init__()
        h1 = max(64, 8 * d)
        h2 = max(32, 4 * k)
        self.net = nn.Sequential(
            nn.Linear(d, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, k),
        )

    def forward(self, x):
        return self.net(x)

    def get_features(self, x):
        """Return the penultimate-layer representation (after second ReLU)."""
        return self.net[:4](x)


class MLPToyClassifierV2(nn.Module):
    """
    3-hidden-layer uniform-width MLP for 2-D toy classification.

    Architecture: d → 64 → 64 → 64 → k  (all hidden layers width 64)

    Removes the asymmetric bottleneck of MLPToyClassifier (h2=32) and
    matches the standard used in deep-uncertainty toy experiments:
      Mukhoti et al. "Deep Deterministic Uncertainty: A New Simple Baseline",
      NeurIPS 2023, arXiv:2102.11582, §5.1.

    Parameters
    ----------
    d : int – input (ambient) dimension
    k : int – number of classes
    """

    def __init__(self, d: int, k: int, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, k),
        )

    def forward(self, x):
        return self.net(x)

    def get_features(self, x):
        """Return the penultimate-layer representation (after third ReLU)."""
        return self.net[:6](x)


class LinearToyClassifier(nn.Module):
    """
    Linear classifier (logistic regression) — single fully-connected layer.

    Useful as a baseline: if the Gaussian classes are linearly separable,
    this will achieve near-perfect accuracy; any gap vs MLPToyClassifier
    reflects the benefit of non-linear decision boundaries.

    Parameters
    ----------
    d : int – input (ambient) dimension
    k : int – number of classes
    """

    def __init__(self, d: int, k: int):
        super().__init__()
        self.net = nn.Linear(d, k)

    def forward(self, x):
        return self.net(x)
