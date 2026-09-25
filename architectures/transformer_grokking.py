"""
transformer_grokking.py
=======================
1-layer Transformer for modular arithmetic grokking.

Exact architecture from:
  Power et al. (2022) "Grokking: Generalization Beyond Overfitting on
    Small Algorithmic Datasets"  arXiv:2201.02177
  Nanda et al. (2023) "Progress Measures for Grokking via Mechanistic
    Interpretability"  arXiv:2301.05217

Architecture:
  - d_model = 128, n_heads = 4, d_mlp = 512
  - ReLU activation in MLP block
  - No LayerNorm (Nanda et al. §A explicitly states this)
  - Learned token + positional embeddings
  - Vocab: p digit tokens {0..p-1} + 1 "=" token (ID = p)
  - Input sequence: [a, b, =]  (length 3)
  - Output: logits over p classes, read from position 2 (the "=" position)

Note on forward() dtype:
  train_with_snapshots() in train.py casts all inputs to float32.
  forward() converts back to long before the embedding lookup.
"""

import torch
import torch.nn as nn


class TransformerModArith(nn.Module):
    """
    1-layer Transformer for (a + b) mod p classification.

    Follows Power et al. (arXiv:2201.02177) and Nanda et al. (arXiv:2301.05217):
      - Token IDs:  a ∈ {0..p-1},  b ∈ {0..p-1},  "=" token ID = p
      - Input sequence length = 3:  [a_id, b_id, eq_id]
      - Residual stream: h = embed(x) + pos_embed(pos)
      - 1 attention layer (no LayerNorm) with residual
      - 1 MLP block (ReLU, no LayerNorm) with residual
      - Unembed from position-2 token ("=") → logits over p classes

    Parameters
    ----------
    p       : int – prime modulus; output classes = p, vocab size = p+1
    d_model : int – embedding dimension (default 128)
    n_heads : int – number of attention heads (default 4)
    d_mlp   : int – MLP hidden dimension (default 512)
    """

    def __init__(self, p, d_model=128, n_heads=4, d_mlp=512):
        super().__init__()
        self.p     = p
        vocab_size = p + 1   # p digit tokens + "=" token
        seq_len    = 3       # [a, b, =]

        self.embed     = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(seq_len, d_model)

        self.attn = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True, bias=True)

        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_mlp),
            nn.ReLU(),
            nn.Linear(d_mlp, d_model),
        )
        self.unembed = nn.Linear(d_model, p, bias=False)
        self._init_weights()

    def _init_weights(self):
        """Xavier uniform for linear layers; N(0, 0.02) for embeddings."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, x):
        """
        Parameters
        ----------
        x : LongTensor or FloatTensor [B, 3] – token IDs [a_id, b_id, eq_id]
            FloatTensor is accepted (and cast to long) so that this model
            works with train_with_snapshots(), which casts inputs to float32.

        Returns
        -------
        logits : Tensor [B, p] – pre-softmax class scores
        """
        if x.dtype != torch.long:
            x = x.long()

        pos = torch.arange(x.shape[1], device=x.device)   # [3]
        h   = self.embed(x) + self.pos_embed(pos)          # [B, 3, d_model]

        # Attention block — no LayerNorm
        h_attn, _ = self.attn(h, h, h)
        h = h + h_attn                                     # residual

        # MLP block — no LayerNorm
        h = h + self.mlp(h)                                # residual

        # Read from the "=" position (index 2) and unembed
        return self.unembed(h[:, 2, :])                    # [B, p]
