"""
mlp_cifar10.py
==============
Neural network architectures for CIFAR-10 experiments.

Classes
-------
MLPCifar10Classifier  – 4-hidden-layer MLP (3072 → 1024 → 512 → 256 → k)
"""

import torch
import torch.nn as nn


class MLPCifar10Classifier(nn.Module):
    """
    4-hidden-layer MLP for flattened CIFAR-10 classification.

    Architecture: 3072 → 1024 → 512 → 256 → k
    Uses ReLU activations and dropout for regularisation.

    Parameters
    ----------
    d       : int   – input dimension (default 3072 for flattened CIFAR-10 32×32×3)
    k       : int   – number of classes (default 10)
    dropout : float – dropout probability (default 0.4)
    """

    def __init__(self, d: int = 3072, k: int = 10, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(d, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(256, k)

    def forward(self, x):
        return self.classifier(self.features(x))

    def get_features(self, x):
        """Return the 256-d penultimate representation."""
        with torch.no_grad():
            return self.features(x)
