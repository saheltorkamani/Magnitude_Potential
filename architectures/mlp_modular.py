"""
mlp_modular.py
==============
MLP classifier for modular arithmetic (grokking) experiments.

Reference
---------
"The Geometry of Grokking: Norm Minimization on the Zero-Loss Manifold"
arXiv:2511.01938, Section 7.2–7.3.

Network formula (eq. from the paper):
    Ŷ_i = σ(E_{a_i} + E_{b_i}) W

where E ∈ R^{p × d_h} is the first-layer (embedding) weight matrix,
W ∈ R^{d_h × p} is the second-layer weight matrix, and σ = LeakyReLU.
No bias terms (consistent with the paper's theoretical formulation).

Default hyperparameters match the paper's supplementary training script:
    p = 37,  d_h = 512,  σ = LeakyReLU,  E ~ N(0, p^{-1/2})
"""

import math
import torch
import torch.nn as nn


class MLPModArithClassifier(nn.Module):
    """
    2-layer MLP for (a + b) mod p classification.

    Follows arXiv:2511.01938 (Sections 7.2–7.3) exactly:
      - Input:  X_i = e_{a_i} + e_{b_i}  in R^p  (sum of unit vectors)
      - Hidden: h_i = ReLU(X_i @ E)  where  E in R^{p x hidden}
      - Output: Ŷ_i = h_i @ W         where  W in R^{hidden x p}
      - No bias terms in either layer
      - First-layer initialisation: E ~ N(0, p^{-1/2})  (Section 7.3)

    Parameters
    ----------
    p      : int – prime modulus; input dim = p, output classes = p
    hidden : int – hidden layer width d_h (default 512, as in arXiv:2511.01938 §7.3)
    """

    def __init__(self, p, hidden=512):
        super().__init__()
        self.embedding   = nn.Linear(p, hidden, bias=False)   # E  in R^{p x hidden}
        self.output      = nn.Linear(hidden, p, bias=False)   # W  in R^{hidden x p}
        self.leaky_relu  = nn.LeakyReLU()
        self._init_weights(p)

    def _init_weights(self, p):
        """Initialise E ~ N(0, p^{-1/2}) as in arXiv:2511.01938 Section 7.3."""
        std = 1.0 / math.sqrt(p)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=std)
        nn.init.normal_(self.output.weight,    mean=0.0, std=std)

    def forward(self, x):
        return self.output(self.leaky_relu(self.embedding(x)))
