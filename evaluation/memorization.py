"""
memorization.py
===============
Feldman (2020) Memorization Value.

For each training point i, the Memorization Value is:

    mem[i] = mean_{k : i ∈ S_k} P(y_i | x_i ; h_k)
           − mean_{k : i ∉ S_k} P(y_i | x_i ; h_k)

where h_k is a model trained on random subset S_k  (|S_k| = ⌊p · N⌋).

Interpretation
--------------
  mem[i] ≈ 1   – model is only confident on point i when it was trained on it
                 (strong memorisation — the point contributes a rare pattern)
  mem[i] ≈ 0   – model generalises: similar confidence whether or not i was seen
  mem[i] < 0   – unusual (training on i actually hurts confidence on i)

Reference
---------
Feldman, V. (2020). Does Learning Require Memorization? A Short Tale About a
Long Tail. In Proc. 52nd STOC.

Public API
----------
compute_memorization  – train K subsampled models, return memorization scores [N]
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
import torch.nn.functional as F

from train import train as _train, _to_tensor
from prepare_datsets import DEVICE


# ── Memorization Value ────────────────────────────────────────────────────────

def compute_memorization(model_cls, model_kwargs, X_train, y_train,
                          K=100, p=0.7, epochs=200, lr=1e-3,
                          seed=0, device=None, verbose=True):
    """
    Compute Feldman 2020 Memorization Values for all training points.

    Trains K models, each on a random subset of size ⌊p·N⌋.
    For each point i, tracks which models included it (in-models) and which
    did not (out-models).  The score is the difference in mean softmax
    P(true label) between in-models and out-models.

    Parameters
    ----------
    model_cls    : class  – model constructor (same architecture as target)
    model_kwargs : dict   – constructor args, e.g. {'d': 784, 'k': 10}
    X_train      : Tensor or array [N, D]
    y_train      : Tensor or array [N], long
    K            : int   – number of subsampled models (paper uses 500–2000;
                           100 gives a useful approximation quickly)
    p            : float – fraction of N used per model (paper uses 0.7)
    epochs       : int   – training epochs per model
    lr           : float – Adam learning rate
    seed         : int   – RNG seed for reproducibility
    device       : torch.device or None
    verbose      : bool  – print progress every 10 models

    Returns
    -------
    np.ndarray [N]  – memorization values in [−1, 1]
        Positive → point is memorised (model only confident when it saw the point).
        Near zero → point generalises well.
    """
    if device is None:
        device = DEVICE

    X_t = _to_tensor(X_train, torch.float32, device)
    y_t = _to_tensor(y_train, torch.long,    device)
    N   = len(y_t)
    rng = np.random.default_rng(seed)

    in_prob_sum  = np.zeros(N, dtype=np.float64)
    out_prob_sum = np.zeros(N, dtype=np.float64)
    in_count     = np.zeros(N, dtype=np.int64)
    out_count    = np.zeros(N, dtype=np.int64)

    subset_size = max(1, int(p * N))

    for k in range(K):
        # ── sample random in-set ───────────────────────────────────────────
        perm    = rng.permutation(N)
        in_idx  = perm[:subset_size]
        in_mask = np.zeros(N, dtype=bool)
        in_mask[in_idx] = True

        # ── train on subset ────────────────────────────────────────────────
        X_sub = X_t[in_idx]
        y_sub = y_t[in_idx]
        model = model_cls(**model_kwargs)
        model = _train(model, X_sub, y_sub, epochs=epochs, lr=lr, device=device)
        model.eval()

        # ── softmax P(true label) for ALL N points ─────────────────────────
        with torch.no_grad():
            probs  = F.softmax(model(X_t), dim=1)               # [N, k]
            p_true = probs[torch.arange(N), y_t].cpu().numpy()  # [N]

        in_prob_sum[in_mask]    += p_true[in_mask]
        out_prob_sum[~in_mask]  += p_true[~in_mask]
        in_count[in_mask]       += 1
        out_count[~in_mask]     += 1

        if verbose and (k + 1) % 10 == 0:
            print(f'  [memorization] {k + 1}/{K} models done')

    # ── memorization = in_mean − out_mean ─────────────────────────────────────
    in_mean  = np.where(in_count  > 0, in_prob_sum  / in_count,  0.0)
    out_mean = np.where(out_count > 0, out_prob_sum / out_count, 0.0)

    return (in_mean - out_mean).astype(np.float32)
