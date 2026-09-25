"""
flatness.py
===========
Two relative flatness measures for grokking analysis.

──────────────────────────────────────────────────────────────────────────────
Measure 1  (arXiv:2509.17738)
──────────────────────────────────────────────────────────────────────────────
For a model f(x, w) = g(W φ(x)) with penultimate weight matrix W ∈ R^{d×m}
and penultimate features φ:

    κ(w) = Σ_{s,s'} ⟨W_s, W_{s'}⟩ · Tr(H_{s,s'}(w, φ(S)))

Practical upper bound (used for computation):

    κ(w) ≤ ‖W‖²_F · (1/N) Σ_i ‖φ(x_i)‖² · Tr(H_z_i)

where φ(x_i) are the penultimate features (fixed), W is the last linear layer
weight matrix, and Tr(H_z_i) is the analytical trace of the per-sample Hessian
of the loss w.r.t. the logits z.

This matches the authors' actual implementation in training_utils.py exactly:
    hessian_first  = Σ_c p_c(1-p_c)           (CE)   or  2     (MSE)
    hessian_second = ‖φ(x)‖²                  (penultimate feature norm squared)
    κ              = ‖W‖²_F · mean(hessian_first × hessian_second)

Analytical Tr(H_z) per sample:
    MSE (mean reduction, K outputs): Tr(H_z) = 2
    Cross-entropy (softmax):         Tr(H_z) = Σ_c p_c(1 - p_c)

──────────────────────────────────────────────────────────────────────────────
Measure 2  (Petzka et al., 2021)  — exact neuronwise formula
──────────────────────────────────────────────────────────────────────────────
"Relative Flatness and Generalization", Petzka et al. NeurIPS 2021.
GitHub: kampmichael/RelativeFlatnessAndGeneralization

Exact formula for the last linear layer W ∈ R^{K×d}  (K outputs, d features):

    κ = Σᵢ Σⱼ ⟨wᵢ, wⱼ⟩ · Tr(Hᵢⱼ)

where wᵢ is the i-th row of W and Hᵢⱼ = ∂²L/(∂wᵢ ∂wⱼ) ∈ R^{d×d}.

Via the chain rule for z = Wφ(x), this reduces to:

    κ = (1/N) Σₓ ‖φ(x)‖² · Tr(WWᵀ H_z(x))

Analytical Tr(WWᵀ H_z) per sample:
    MSE:  (2/K) ‖W‖²_F
    CE:   Σᵢ ‖wᵢ‖² pᵢ − ‖Wᵀp‖²

No Monte Carlo / Hutchinson estimator needed — fully closed form.

Public API
----------
relative_flatness_bound       – κ upper bound  (arXiv:2509.17738)
penultimate_weight_norm_sq    – ‖W‖²_F for the last linear layer
compute_flatness_traj         – κ upper-bound trajectory over snapshots

petzka_relative_flatness      – κ exact  (Petzka et al. 2021, neuronwise)
compute_petzka_traj           – κ exact trajectory over snapshots
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Optional, Tuple


# ── helpers ───────────────────────────────────────────────────────────────────

def _get_last_linear(model: nn.Module) -> nn.Linear:
    """Return the last nn.Linear layer in the model (penultimate weight W)."""
    last = None
    for m in model.modules():
        if isinstance(m, nn.Linear):
            last = m
    if last is None:
        raise ValueError('No nn.Linear layer found in model.')
    return last


def penultimate_weight_norm_sq(model: nn.Module) -> float:
    """
    Frobenius norm squared of the last linear layer's weight matrix W.

    ‖W‖²_F = Σ_{i,j} W_{ij}²
    """
    W = _get_last_linear(model).weight   # [out, in]
    return float(W.norm('fro').item() ** 2)


def relative_flatness_bound(
        model:      nn.Module,
        X:          torch.Tensor,
        y:          torch.Tensor,
        loss_type:  str = 'mse',
        device:     Optional[torch.device] = None,
) -> Tuple[float, float, float]:
    """
    Compute the practical relative flatness upper bound from arXiv:2509.17738
    using the closed-form analytical approach (matching the authors' code):

        κ ≤ ‖W‖²_F · (1/N) Σ_i ‖φ(x_i)‖² · Tr(H_z_i)

    Features φ are captured via a forward hook and treated as fixed.
    Tr(H_z) is computed analytically per sample:
        - 'mse'  : Tr(H_z) = 2             (MSE loss with mean reduction)
        - 'ce'   : Tr(H_z) = Σ_c p_c(1-p_c)  (softmax cross-entropy)

    Parameters
    ----------
    model     : nn.Module  – model to evaluate (will be set to eval mode)
    X         : Tensor [N, D]  – training inputs
    y         : Tensor [N]     – training labels (unused for mse trace, kept for API)
    loss_type : str  – 'mse' or 'ce'  (default 'mse')
    device    : torch.device or None

    Returns
    -------
    flatness        : float  – κ upper bound
    weight_norm_sq  : float  – ‖W‖²_F
    mean_phi_trace  : float  – (1/N) Σ_i ‖φ(x_i)‖² · Tr(H_z_i)
    """
    if device is None:
        device = next(model.parameters()).device

    X = X.to(device)
    model.eval()

    last = _get_last_linear(model)

    # ── Capture penultimate features via hook ─────────────────────────────────
    _feat: dict = {}

    def _hook(_module, inp, _out):
        _feat['phi'] = inp[0]   # [N, in_features]

    handle = last.register_forward_hook(_hook)
    with torch.no_grad():
        logits = model(X)   # [N, K]
    handle.remove()

    phi = _feat['phi']   # [N, in_features]

    # ── ‖φ(x_i)‖² per sample ─────────────────────────────────────────────────
    phi_norm_sq = (phi ** 2).sum(dim=1)   # [N]

    # ── Tr(H_z_i) per sample (analytical) ────────────────────────────────────
    if loss_type == 'mse':
        # MSE with mean reduction: ∂²L/∂z_c² = 2/K  → Tr = K × (2/K) = 2
        trace_hz = torch.full((logits.shape[0],), 2.0, device=device)
    elif loss_type in ('ce', 'cross_entropy'):
        # Softmax CE: Tr(H_z) = Σ_c p_c(1-p_c)
        probs = torch.softmax(logits, dim=1)
        trace_hz = (probs * (1 - probs)).sum(dim=1)   # [N]
    else:
        raise ValueError(f"Unknown loss_type: {loss_type!r}. Use 'mse' or 'ce'.")

    # ── κ = ‖W‖²_F · mean(‖φ‖² · Tr(H_z)) ───────────────────────────────────
    w_norm_sq      = penultimate_weight_norm_sq(model)
    mean_phi_trace = float((phi_norm_sq * trace_hz).mean().item())
    flatness       = w_norm_sq * mean_phi_trace

    return flatness, w_norm_sq, mean_phi_trace


# ── trajectory over snapshots ─────────────────────────────────────────────────

def compute_flatness_traj(
        snapshots:    List[dict],
        model_cls,
        model_kwargs: dict,
        X_train:      torch.Tensor,
        y_train:      torch.Tensor,
        loss_type:    str = 'mse',
        device:       Optional[torch.device] = None,
        snap_step:    int = 1,
        # legacy parameter — accepted but ignored
        loss_fn=None,
        n_samples:    int = 20,
) -> dict:
    """
    Compute relative flatness at every (sub-sampled) snapshot.

    For each snapshot the model weights are restored from 'model_state_dict',
    flatness is computed on the training set using the closed-form formula.

    Parameters
    ----------
    snapshots    : list[dict]  – from run_grokking / train_with_snapshots
    model_cls    : class       – e.g. MLPModArithClassifier
    model_kwargs : dict        – constructor kwargs, e.g. {'p': 37}
    X_train      : Tensor [N, D]
    y_train      : Tensor [N]
    loss_type    : str  – 'mse' or 'ce'  (default 'mse')
    device       : torch.device or None
    snap_step    : int  – subsample every snap_step snapshots (default: all)
    loss_fn      : ignored (kept for backward compatibility)
    n_samples    : ignored (kept for backward compatibility)

    Returns
    -------
    dict with keys:
        'epochs'          : np.ndarray [T]
        'flatness'        : np.ndarray [T]  – κ upper bound
        'weight_norm_sq'  : np.ndarray [T]  – ‖W‖²_F
        'mean_phi_trace'  : np.ndarray [T]  – (1/N) Σ ‖φ‖² · Tr(H_z)
        'trace_hessian'   : np.ndarray [T]  – alias for mean_phi_trace (legacy key)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    X_train = X_train.to(device)
    y_train = y_train.to(device)

    sub_snaps = snapshots[::snap_step]
    total     = len(sub_snaps)

    epochs_out = []
    flat_out   = []
    wnorm_out  = []
    pt_out     = []

    model = model_cls(**model_kwargs).to(device)

    for idx, s in enumerate(sub_snaps):
        model.load_state_dict(
            {k: v.to(device) for k, v in s['model_state_dict'].items()})

        f, wn, pt = relative_flatness_bound(
            model, X_train, y_train, loss_type=loss_type, device=device)

        epochs_out.append(s['epoch'])
        flat_out.append(f)
        wnorm_out.append(wn)
        pt_out.append(pt)

        if (idx + 1) % 10 == 0 or (idx + 1) == total:
            print(f'  {idx+1}/{total}  ep={s["epoch"]:>7}  '
                  f'κ={f:.4f}  ‖W‖²={wn:.4f}  mean(‖φ‖²·Tr)={pt:.4f}',
                  flush=True)

    pt_arr = np.array(pt_out)
    return {
        'epochs':         np.array(epochs_out),
        'flatness':       np.array(flat_out),
        'weight_norm_sq': np.array(wnorm_out),
        'mean_phi_trace': pt_arr,
        'trace_hessian':  pt_arr,   # legacy alias
    }


# ══════════════════════════════════════════════════════════════════════════════
# Petzka et al. (2021) — exact neuronwise relative flatness
# ══════════════════════════════════════════════════════════════════════════════
#
# From the paper's GitHub (kampmichael/RelativeFlatnessAndGeneralization),
# the exact formula for a fully-connected layer with weight matrix W ∈ R^{K×d}
# (K output neurons, d input features) is:
#
#     κ = Σᵢ Σⱼ ⟨wᵢ, wⱼ⟩ · Tr(Hᵢⱼ)
#
# where wᵢ is the i-th row of W (weight vector for output neuron i) and
# Hᵢⱼ ∈ R^{d×d} is the block of the loss Hessian ∂²L/(∂wᵢ ∂wⱼ).
#
# For the last linear layer z = W φ(x), the chain rule gives:
#
#     ∂²L / (∂W_{ik} ∂W_{jl}) = (∂²L/∂zᵢ∂zⱼ) · φₖ · φₗ
#
# so Tr(Hᵢⱼ) = Σₖ (H_z)ᵢⱼ · φₖ² = (H_z)ᵢⱼ · ‖φ‖²
#
# Therefore (averaging over N training samples):
#
#     κ = (1/N) Σₓ ‖φ(x)‖² · Tr(WWᵀ H_z(x))
#
# where Tr(WWᵀ H_z) is the Frobenius inner product ⟨WWᵀ, H_z⟩_F.
#
# Analytical Tr(WWᵀ H_z) per sample — closed form, no Hessian inversion:
#
#   MSE (mean reduction, K outputs):
#       H_z = (2/K) I_K
#       Tr(WWᵀ H_z) = (2/K) ‖W‖²_F           (constant across samples)
#
#   Cross-entropy (softmax, p = softmax(z)):
#       H_z = diag(p) − p pᵀ
#       Tr(WWᵀ H_z) = Σᵢ ‖wᵢ‖² pᵢ − ‖Wᵀp‖²
#
# This matches the authors' neuronwise implementation exactly and requires
# only a single forward pass (no second-order autograd or Monte Carlo).
# ──────────────────────────────────────────────────────────────────────────────

def petzka_relative_flatness(
        model:      nn.Module,
        X:          torch.Tensor,
        y:          torch.Tensor,
        loss_type:  str = 'ce',
        device:     Optional[torch.device] = None,
) -> Tuple[float, float, float]:
    """
    Exact Petzka et al. (2021) neuronwise relative flatness for the last
    linear layer, computed analytically in closed form.

        κ = (1/N) Σₓ ‖φ(x)‖² · Tr(WWᵀ H_z(x))

    Analytical Tr(WWᵀ H_z) per sample:
        CE:  Σᵢ ‖wᵢ‖² pᵢ − ‖Wᵀp‖²    (w_i = i-th row of W)
        MSE: (2/K) ‖W‖²_F              (constant across samples)

    Parameters
    ----------
    model     : nn.Module
    X         : Tensor [N, D]  – training inputs
    y         : Tensor [N]     – training labels (unused for trace, kept for API)
    loss_type : 'ce' or 'mse'
    device    : torch.device or None

    Returns
    -------
    kappa          : float  – κ  (exact Petzka neuronwise measure)
    w_norm_sq      : float  – ‖W‖²_F  (last linear layer)
    mean_phi_trace : float  – (1/N) Σₓ ‖φ(x)‖² · Tr(WWᵀ H_z(x))  (= kappa)
    """
    if device is None:
        device = next(model.parameters()).device

    X = X.to(device)
    model.eval()

    last = _get_last_linear(model)
    W    = last.weight   # [K, d]
    K    = W.shape[0]

    # ── Capture penultimate features via hook ─────────────────────────────────
    _feat: dict = {}

    def _hook(_module, inp, _out):
        _feat['phi'] = inp[0]   # [N, d]

    handle = last.register_forward_hook(_hook)
    with torch.no_grad():
        logits = model(X)   # [N, K]
    handle.remove()

    phi = _feat['phi']                        # [N, d]
    phi_norm_sq = (phi ** 2).sum(dim=1)       # [N]

    # ── ‖W‖²_F ───────────────────────────────────────────────────────────────
    w_norm_sq = float((W ** 2).sum().item())  # scalar

    # ── Tr(WWᵀ H_z) per sample (analytical) ──────────────────────────────────
    if loss_type == 'mse':
        # H_z = (2/K) I_K  →  Tr(WWᵀ H_z) = (2/K) ‖W‖²_F  (constant)
        tr_WWT_Hz = torch.full((logits.shape[0],),
                               (2.0 / K) * w_norm_sq,
                               device=device)

    elif loss_type in ('ce', 'cross_entropy'):
        # H_z = diag(p) − ppᵀ
        # Tr(WWᵀ H_z) = Σᵢ ‖wᵢ‖² pᵢ − ‖Wᵀp‖²
        probs    = torch.softmax(logits, dim=1)          # [N, K]
        w_row_sq = (W ** 2).sum(dim=1)                   # [K]  ‖wᵢ‖² per row
        term1    = (probs * w_row_sq.unsqueeze(0)).sum(dim=1)   # [N]  Σᵢ ‖wᵢ‖² pᵢ
        Wt_p     = probs @ W                             # [N, d]  Wᵀp per sample
        term2    = (Wt_p ** 2).sum(dim=1)               # [N]  ‖Wᵀp‖²
        tr_WWT_Hz = term1 - term2                        # [N]

    else:
        raise ValueError(f"Unknown loss_type: {loss_type!r}. Use 'ce' or 'mse'.")

    # ── κ = mean_x( ‖φ(x)‖² · Tr(WWᵀ H_z(x)) ) ─────────────────────────────
    mean_phi_trace = float((phi_norm_sq * tr_WWT_Hz).mean().item())
    kappa          = mean_phi_trace

    return kappa, w_norm_sq, mean_phi_trace


def compute_petzka_traj(
        snapshots:    List[dict],
        model_cls,
        model_kwargs: dict,
        X_train:      torch.Tensor,
        y_train:      torch.Tensor,
        loss_type:    str = 'ce',
        device:       Optional[torch.device] = None,
        snap_step:    int = 1,
) -> dict:
    """
    Compute exact Petzka et al. (2021) relative flatness at every
    (sub-sampled) snapshot.

    Parameters
    ----------
    snapshots    : list[dict]  – from run_grokking / train_with_snapshots
    model_cls    : class       – e.g. MLPModArithClassifier
    model_kwargs : dict        – constructor kwargs
    X_train      : Tensor [N, D]
    y_train      : Tensor [N]
    loss_type    : 'ce' or 'mse'  (must match training loss)
    device       : torch.device or None
    snap_step    : int  – subsample every snap_step snapshots (default: all)

    Returns
    -------
    dict with keys:
        'epochs'          : np.ndarray [T]
        'rf'              : np.ndarray [T]  – κ  (exact Petzka measure)
        'weight_norm_sq'  : np.ndarray [T]  – ‖W‖²_F  (last linear layer)
        'trace_hw'        : np.ndarray [T]  – alias for 'rf' (legacy compat)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    X_train = X_train.to(device)
    y_train = y_train.to(device)

    sub_snaps = snapshots[::snap_step]
    total     = len(sub_snaps)

    epochs_out = []
    rf_out     = []
    wn_out     = []

    model = model_cls(**model_kwargs).to(device)

    for idx, s in enumerate(sub_snaps):
        model.load_state_dict(
            {k: v.to(device) for k, v in s['model_state_dict'].items()})

        kappa, wn, _ = petzka_relative_flatness(
            model, X_train, y_train, loss_type=loss_type, device=device)

        epochs_out.append(s['epoch'])
        rf_out.append(kappa)
        wn_out.append(wn)

        if (idx + 1) % 10 == 0 or (idx + 1) == total:
            print(f'  {idx+1}/{total}  ep={s["epoch"]:>7}  '
                  f'κ={kappa:.6f}  ‖W‖²_F={wn:.4f}',
                  flush=True)

    rf_arr = np.array(rf_out)
    return {
        'epochs':         np.array(epochs_out),
        'rf':             rf_arr,
        'weight_norm_sq': np.array(wn_out),
        'trace_hw':       rf_arr,   # legacy alias
    }
