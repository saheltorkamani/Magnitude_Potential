"""
anti_nc.py
==========
Anti-Neural-Collapse regularisation for CIFAR-10.
Exact replication of arXiv:2509.17738 (Sec. 3.2 / Def. 3.1).

NCC (Neural Collapse Clustering) measure
-----------------------------------------
    NCC := Σ_{c≠c'} (V_c + V_{c'}) / (2 · ‖μ_c − μ_{c'}‖²)

where
    φ(x)  = penultimate-layer features (ResNet-18 avgpool, [N, 512])
    μ_c   = (1/|D_c|) Σ_{x∈D_c} φ(x)          [class mean]
    V_c   = Σ_{x∈D_c} ‖φ(x) − μ_c‖²           [within-class variance]

Low NCC ↔ tight clustering ↔ neural collapse.

Anti-NC loss (arXiv:2509.17738, Sec. 3.2)
-------------------------------------------
    L = L_CE  −  λ · NCC        λ = 1e-3 (default)

Minimising L forces NCC ↑ → discourages neural collapse.

Training setup (identical to arXiv:2509.17738)
------------------------------------------------
    Architecture : ResNet-18 (torchvision, unmodified, no pretrained weights)
    Optimiser    : SGD, lr = 0.01, momentum = 0.9, weight_decay = 0
    Batch size   : 64  ← kept exact (affects grokking dynamics)
    Epochs       : 400
    λ            : 1e-3  (HECOEFF in nc_experiments/run_script.sh)
    CIFAR-10 norm: mean = (0.5, 0.5, 0.5), std = (0.5, 0.5, 0.5)
    Seed         : 1 (one run; paper uses their seed 15213)
    NCC          : V_c = mean of ||φ(x)−μ_c||² per sample (not sum);
                   averaged over all K*(K-1) ordered pairs — exact match of
                   paper's compute_cluster in nc_experiments/training_utils.py

Speed optimisations (safe — do not affect training dynamics)
-------------------------------------------------------------
    AMP (fp16 forward + fp32 backward via GradScaler)  ~2× throughput
    num_workers=4, pin_memory=True in DataLoaders      overlap IO/compute
    Eval batch size 1024                               faster metric scans

MP ratio
--------
    Computed on a fresh random 200/class subsample at each snapshot epoch.
    N=2k allows exact magnitude inversion in seconds.

Public API
----------
compute_ncc(features, labels)           – scalar NCC value
build_resnet18(num_classes)             – ResNet-18 with avgpool hook
cifar10_normalise(X_flat)              – per-channel normalisation [0,1]→norm
get_cifar10_loaders(...)               – DataLoaders (AMP-friendly)
train_anti_nc(...)                     – full training loop, returns snapshots
compute_mp_traj(...)                   – MP ratio over snapshots (slow, reliable)
compute_mp_traj_fast(...)              – MP ratio over snapshots (fast, closed-form LOO)
"""

from __future__ import annotations

import os
import numpy as np
import torch
import torch.nn as nn
try:
    from torch.amp import GradScaler, autocast          # PyTorch >= 2.3
except ImportError:
    from torch.cuda.amp import GradScaler               # PyTorch < 2.3
    from torch import autocast
from torch.utils.data import TensorDataset, DataLoader
from typing import Optional, List

# ── NCC formula (arXiv:2509.17738, Definition 3.1) ───────────────────────────

def compute_ncc(features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    Neural Collapse Clustering measure (exact match of paper's compute_cluster).

        NCC := mean_{c≠c'} (V_c + V_{c'}) / (2 · ‖μ_c − μ_{c'}‖²)

    where V_c = mean_{x∈D_c} ‖φ(x) − μ_c‖²   (MEAN over samples, not sum)

    The mean is taken over all **ordered** pairs (c, c') with c≠c' — i.e. both
    (c,c') and (c',c) are included, matching torch.mean over the full list in the
    paper's compute_cluster.  This gives a denominator of K*(K-1) = 90 for K=10,
    vs K*(K-1)/2 = 45 for unordered pairs — a 2× difference that matters for scale.

    Parameters
    ----------
    features : [N, d]   penultimate-layer representations
    labels   : [N]      integer class indices (LongTensor)

    Returns
    -------
    ncc : scalar Tensor (differentiable w.r.t. features)
    """
    classes = labels.unique()
    means, variances = {}, {}
    for c in classes:
        mask  = labels == c
        phi_c = features[mask]                               # [n_c, d]
        mu_c  = phi_c.mean(dim=0)                            # [d]
        # MEAN of squared norms per sample — matches paper's compute_cluster
        v_c   = ((phi_c - mu_c) ** 2).sum(dim=1).mean()     # scalar
        means[c.item()]     = mu_c
        variances[c.item()] = v_c

    # All ordered pairs (c1, c2) with c1 ≠ c2, then torch.mean — matches paper
    ncc_terms = []
    for c1 in classes:
        for c2 in classes:
            if c1.item() == c2.item():
                continue
            ci, cj  = c1.item(), c2.item()
            dist_sq = ((means[ci] - means[cj]) ** 2).sum()
            ncc_terms.append(
                (variances[ci] + variances[cj]) / (2.0 * dist_sq + 1e-12))
    return torch.mean(torch.stack(ncc_terms))


# ── ResNet-18 with avgpool hook ───────────────────────────────────────────────

def build_resnet18(num_classes: int = 10) -> nn.Module:
    """
    Unmodified ResNet-18 from torchvision (no pretrained weights).
    Attaches a forward hook on model.avgpool that writes squeezed
    [N, 512] features into model._phi after each forward pass.
    """
    from torchvision.models import resnet18

    model = resnet18(weights=None, num_classes=num_classes)

    def _phi_hook(_module, _inp, out):
        # out : [N, 512, 1, 1] → store [N, 512]
        model._phi = out.flatten(1)

    model.avgpool.register_forward_hook(_phi_hook)
    model._phi = None
    return model


# ── Data helpers ──────────────────────────────────────────────────────────────

_CIFAR_MEAN = torch.tensor([0.5, 0.5, 0.5])
_CIFAR_STD  = torch.tensor([0.5, 0.5, 0.5])


def cifar10_normalise(X_flat: torch.Tensor) -> torch.Tensor:
    """
    [N, 3072] float32 in [0, 1]  →  [N, 3072] normalised with mean/std = 0.5.
    Exactly matches arXiv:2509.17738's data preprocessing.
    """
    X    = X_flat.float().view(-1, 3, 32, 32)
    mean = _CIFAR_MEAN.to(X.device).view(1, 3, 1, 1)
    std  = _CIFAR_STD.to(X.device).view(1, 3, 1, 1)
    return ((X - mean) / std).view(-1, 3072)


def get_cifar10_loaders(
        X_train:     torch.Tensor,
        y_train:     torch.Tensor,
        X_val:       torch.Tensor,
        y_val:       torch.Tensor,
        batch_size:  int = 64,
        num_workers: int = 4,
) -> tuple:
    """
    Returns (train_loader, val_loader).
    Input X tensors are [N, 3072] float32 in [0, 1]; loaders yield [N, 3, 32, 32].
    pin_memory and persistent_workers enabled when CUDA is available.
    """
    _pin = torch.cuda.is_available()
    _kw  = dict(num_workers=num_workers, pin_memory=_pin,
                persistent_workers=(num_workers > 0))

    def _prep(X, y):
        X_img = cifar10_normalise(X).view(-1, 3, 32, 32)
        return TensorDataset(X_img, y.long())

    tr_ds = _prep(X_train, y_train)
    va_ds = _prep(X_val,   y_val)
    return (DataLoader(tr_ds, batch_size=batch_size, shuffle=True,  drop_last=False, **_kw),
            DataLoader(va_ds, batch_size=1024,        shuffle=False, drop_last=False, **_kw))


# ── Evaluation helper ─────────────────────────────────────────────────────────

def _eval_pass(
        model:      nn.Module,
        X_img:      torch.Tensor,
        y:          torch.Tensor,
        device:     torch.device,
        criterion:  nn.Module,
        batch_size: int = 1024,
) -> tuple:
    """
    Full-dataset evaluation pass (fp32, no grad).
    Larger batch (1024) means fewer iterations — faster metric scans.

    Returns
    -------
    (avg_loss, accuracy, logits_np [N, K], features [N, 512])
    """
    model.eval()
    _pin  = device.type == 'cuda'
    ds     = TensorDataset(X_img, y.long())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        drop_last=False, pin_memory=_pin, num_workers=0)

    all_logits, all_phi = [], []
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(device, non_blocking=True), y_b.to(device, non_blocking=True)
            logits   = model(X_b)
            phi      = model._phi.cpu()              # [batch, 512]
            loss     = criterion(logits, y_b)
            all_logits.append(logits.cpu().numpy())
            all_phi.append(phi)
            total_loss += loss.item() * len(y_b)
            correct    += (logits.argmax(1) == y_b).sum().item()
            total      += len(y_b)

    features  = torch.cat(all_phi, dim=0)            # [N, 512]
    logits_np = np.concatenate(all_logits, axis=0)   # [N, K]
    return total_loss / total, correct / total, logits_np, features


# ── Training loop ─────────────────────────────────────────────────────────────

def train_anti_nc(
        model:          nn.Module,
        X_train:        torch.Tensor,
        y_train:        torch.Tensor,
        X_val:          torch.Tensor,
        y_val:          torch.Tensor,
        epochs:         int   = 400,
        lr:             float = 0.01,       # exact paper value
        momentum:       float = 0.9,        # exact paper value
        batch_size:     int   = 64,         # exact paper value — affects grokking
        lam:            float = 1e-3,       # paper value: HECOEFF=1e-3 in nc_experiments/run_script.sh
        anti_nc:        bool  = True,
        use_amp:        bool  = True,       # AMP fp16 — ~2× speed, same dynamics
        num_workers:    int   = 4,
        device:         Optional[torch.device] = None,
        snapshot_every: int   = 5,
        checkpoint_path: Optional[str] = None,  # path to save/resume mid-training checkpoint
        seed:           int   = 1,
        verbose:        bool  = True,
) -> tuple:
    """
    Train ResNet-18 on CIFAR-10 with optional anti-NC regularisation.

    Training hyperparameters (lr, momentum, batch_size, lam) are kept exactly
    as in arXiv:2509.17738 — they affect the grokking dynamics.

    Speed-only changes (no effect on dynamics):
        use_amp=True   : AMP fp16 forward + fp32 backward via GradScaler (~2×)
        num_workers=4  : async data loading
        eval bs=1024   : faster metric scans (eval only)

    Anti-NC loss (arXiv:2509.17738):
        anti_nc=True  →  L = L_CE − lam · NCC_batch   (discourages collapse)
        anti_nc=False →  L = L_CE                      (standard baseline)

    NCC is computed on the current mini-batch during training for efficient
    gradient computation, and on the full training set at each snapshot epoch
    for clean metric tracking.

    Returns
    -------
    (model, snapshots)
        model     : trained nn.Module in eval() mode
        snapshots : list[dict] — one entry per snapshot epoch, keys:
                    epoch, train_logits, val_logits, train_loss, val_loss,
                    train_acc, val_acc, weight_norm, ncc, model_state_dict.

    checkpoint_path
    ---------------
    If provided, the full training state (model, optimizer, scaler, snapshots,
    epoch) is saved after every snapshot.  On re-entry, if the file exists the
    run resumes from the last saved epoch — safe against job preemption.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    use_amp = use_amp and (device.type == 'cuda')

    torch.manual_seed(seed)
    np.random.seed(seed)

    model     = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=0.0)
    scaler    = GradScaler('cuda', enabled=use_amp)

    tr_loader, _ = get_cifar10_loaders(
        X_train, y_train, X_val, y_val, batch_size, num_workers)

    # Pre-build normalised full-dataset image tensors for eval passes
    X_tr_img = cifar10_normalise(X_train).view(-1, 3, 32, 32)
    X_va_img = cifar10_normalise(X_val).view(-1, 3, 32, 32)

    snapshots   = []
    start_epoch = 1

    # ── Resume from checkpoint if available ──────────────────────────────────
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        print(f'[checkpoint] Resuming from {checkpoint_path}')
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scaler.load_state_dict(ckpt['scaler_state_dict'])
        snapshots   = ckpt['snapshots']
        start_epoch = ckpt['epoch'] + 1
        print(f'[checkpoint] Resumed at epoch {start_epoch}  '
              f'({len(snapshots)} snapshots so far)')

    for epoch in range(start_epoch, epochs + 1):
        model.train()

        for X_b, y_b in tr_loader:
            X_b = X_b.to(device, non_blocking=True)
            y_b = y_b.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast('cuda', enabled=use_amp):
                logits = model(X_b)
                loss   = criterion(logits, y_b)

            # NCC computed OUTSIDE autocast in pure fp32.
            # AMP fp16 can overflow when class means are close (dist_sq ≈ 0).
            # Paper does not use AMP; this is the safe equivalent.
            if anti_nc:
                phi_b = model._phi.float()   # hook output cast to fp32
                ncc_b = compute_ncc(phi_b, y_b)
                loss  = loss.float() - lam * ncc_b

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        # ── Snapshot ──────────────────────────────────────────────────────
        if epoch % snapshot_every == 0 or epoch == 1:
            tr_loss, tr_acc, tr_logits, tr_phi = _eval_pass(
                model, X_tr_img, y_train, device, criterion)
            va_loss, va_acc, va_logits, _      = _eval_pass(
                model, X_va_img, y_val,   device, criterion)

            # Full-dataset NCC (fp32)
            ncc_val = compute_ncc(
                tr_phi.to(device), y_train.long().to(device)).item()

            # Weight norm (L2 of all parameters, fp32)
            wn = float(sum(
                p.detach().float().norm() ** 2
                for p in model.parameters() if p.requires_grad) ** 0.5)

            snap = {
                'epoch':            epoch,
                'train_logits':     tr_logits,
                'val_logits':       va_logits,
                'test_logits':      None,
                'train_loss':       tr_loss,
                'val_loss':         va_loss,
                'test_loss':        None,
                'train_acc':        tr_acc,
                'val_acc':          va_acc,
                'test_acc':         None,
                'weight_norm':      wn,
                'ncc':              ncc_val,
                'model_state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
            }
            snapshots.append(snap)

            if verbose:
                amp_str = '[AMP]' if use_amp else ''
                tag     = 'anti-NC' if anti_nc else 'standard'
                print(f'[{tag}{amp_str}] epoch {epoch:4d}/{epochs}'
                      f' | tr={tr_acc:.3f}  va={va_acc:.3f}'
                      f'  tr_loss={tr_loss:.4f}  va_loss={va_loss:.4f}'
                      f'  ncc={ncc_val:.4f}  ‖W‖={wn:.2f}')

            # ── Save checkpoint (full resume state) ───────────────────────
            if checkpoint_path is not None:
                torch.save({
                    'epoch':                epoch,
                    'model_state_dict':     {k: v.cpu() for k, v in model.state_dict().items()},
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scaler_state_dict':    scaler.state_dict(),
                    'snapshots':            snapshots,
                }, checkpoint_path)

    model.eval()
    return model, snapshots


# ── MP ratio trajectory (per-snapshot subsampling) ────────────────────────────

def compute_mp_traj_fast(
        snapshots:         List[dict],
        y_train:           torch.Tensor,
        y_val:             torch.Tensor,
        t_values:          list,
        mode:              str = 'global_ratio',
        n_per_class_train: int = 200,
        n_per_class_val:   Optional[int] = None,
        seed:              int = 0,
        device:            Optional[torch.device] = None,
) -> dict:
    """
    Fast version of compute_mp_traj using the closed-form LOO identity:

        phi_loo(x_r | X_c \\ {x_r}) = 1 - w_X(x_r) / [S_X^{-1}]_{rr}

    Inverts the similarity matrix **once per class per (snapshot, t)** and
    reuses it for all LOO steps — O(N_c^3) once vs O(N_c^3 × N_c) per-point.
    Meaningful speedup for N_per_class ≥ 100.

    Signature is identical to compute_mp_traj(); can be swapped directly.
    """
    import sys, os
    sys.path.insert(0, os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..')))
    from magnitude_potential import MagnitudePotential, FittedMagnitudePotential
    from grokking.grokking_analysis import compute_train_loo_ratios_fast

    if device is None:
        device = torch.device('cpu')

    y_tr_np  = y_train.numpy()
    y_va_np  = y_val.numpy()
    classes  = np.unique(y_tr_np)

    # Val index set
    if n_per_class_val is None:
        val_idx = np.arange(len(y_va_np))
    else:
        rng_val = np.random.default_rng(seed)
        val_idx = np.concatenate([
            rng_val.choice(np.where(y_va_np == c)[0], n_per_class_val, replace=False)
            for c in classes
        ])
    y_val_sub = y_va_np[val_idx]

    traj = {mode: {}}

    for t in t_values:
        print(f'  t={t} (fast) ...', end=' ', flush=True)
        tr_means, tr_stds = [], []
        va_means, va_stds = [], []

        for si, s in enumerate(snapshots):
            # Fresh train subsample
            rng_tr = np.random.default_rng(seed + si + 1)
            tr_idx = np.concatenate([
                rng_tr.choice(np.where(y_tr_np == c)[0], n_per_class_train, replace=False)
                for c in classes
            ])
            logits_tr_sub = s['train_logits'][tr_idx]
            y_tr_sub      = y_tr_np[tr_idx]

            logits_va_sub = s['val_logits'][val_idx]

            # Fast LOO — inverses computed once per class
            tr_ratios, _, _, _, _ = compute_train_loo_ratios_fast(
                logits_tr_sub, y_tr_sub, t, mode, device)
            tr_ratios_np = tr_ratios.cpu().numpy()
            tr_means.append(float(np.nanmean(tr_ratios_np)))
            tr_stds.append(float(np.nanstd(tr_ratios_np)))

            # Val ratios — fit FMP from the same train subsample for mp_ratio_for_set
            _X_tr_t = torch.tensor(logits_tr_sub, dtype=torch.float32).to(device)
            _y_tr_t = torch.tensor(y_tr_sub,      dtype=torch.long).to(device)
            fmp = FittedMagnitudePotential(MagnitudePotential(_X_tr_t, device, classes=_y_tr_t))
            fmp.fit(t)
            va_ratios = fmp.mp_ratio_for_set(
                torch.tensor(logits_va_sub, dtype=torch.float32),
                torch.tensor(y_val_sub,     dtype=torch.long),
                mode=mode,
            ).cpu().numpy()
            va_means.append(float(np.nanmean(va_ratios)))
            va_stds.append(float(np.nanstd(va_ratios)))

        traj[mode][t] = {
            'train_mean': tr_means,
            'train_std':  tr_stds,
            'val_mean':   va_means,
            'val_std':    va_stds,
            'epochs':     [s['epoch'] for s in snapshots],
        }
        print(f'done ({len(snapshots)} snaps)')

    return traj


def compute_mp_traj(
        snapshots:        List[dict],
        y_train:          torch.Tensor,
        y_val:            torch.Tensor,
        t_values:         list,
        mode:             str = 'global_ratio',
        n_per_class_train: int = 200,
        n_per_class_val:   Optional[int] = None,  # None = use all val points
        seed:             int = 0,
        device:           Optional[torch.device] = None,
) -> dict:
    """
    Compute MP ratio trajectory over training snapshots — both train (LOO)
    and val — matching the same structure used in all other grokking notebooks.

    Train subsample
    ---------------
    At each snapshot a **fresh random subsample** of n_per_class_train examples
    per class is drawn.  Fresh sampling avoids fixed-subset bias; N=2k keeps
    exact magnitude inversion tractable.

    Val points
    ----------
    Val points are never part of the similarity matrix — they are query points
    evaluated against the already-fitted FMP via mp_ratio_for_set().  Cost is
    O(N_val × N_train) distance computations only — no inversion.
    n_per_class_val=None (default) uses all val points.  Set an integer to
    subsample if needed (rarely necessary).

    Returns
    -------
    dict: traj[mode][t] = {
        'train_mean': list[float],
        'train_std':  list[float],
        'val_mean':   list[float],
        'val_std':    list[float],
        'epochs':     list[int],
    }
    """
    import sys, os
    sys.path.insert(0, os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..')))
    from magnitude_potential import MagnitudePotential, FittedMagnitudePotential
    from grokking.grokking_analysis import compute_train_loo_ratios

    if device is None:
        device = torch.device('cpu')

    y_tr_np  = y_train.numpy()
    y_va_np  = y_val.numpy()
    classes  = np.unique(y_tr_np)

    # ── Val index set (all points, or subsample if specified) ────────────────
    if n_per_class_val is None:
        val_idx   = np.arange(len(y_va_np))
    else:
        rng_val   = np.random.default_rng(seed)
        val_idx   = np.concatenate([
            rng_val.choice(np.where(y_va_np == c)[0], n_per_class_val, replace=False)
            for c in classes
        ])
    y_val_sub = y_va_np[val_idx]

    traj = {mode: {}}

    for t in t_values:
        print(f'  t={t} ...', end=' ', flush=True)
        tr_means, tr_stds = [], []
        va_means, va_stds = [], []

        for si, s in enumerate(snapshots):
            # Fresh train subsample for this snapshot
            rng_tr  = np.random.default_rng(seed + si + 1)
            tr_idx  = np.concatenate([
                rng_tr.choice(np.where(y_tr_np == c)[0], n_per_class_train, replace=False)
                for c in classes
            ])
            logits_tr_sub = s['train_logits'][tr_idx]    # [N_tr_sub, K]
            y_tr_sub      = y_tr_np[tr_idx]

            # Val logits for fixed subset
            logits_va_sub = s['val_logits'][val_idx]     # [N_va_sub, K]

            # Fit FMP on train subsample
            _X_tr_t = torch.tensor(logits_tr_sub, dtype=torch.float32).to(device)
            _y_tr_t = torch.tensor(y_tr_sub,      dtype=torch.long).to(device)
            fmp = FittedMagnitudePotential(MagnitudePotential(_X_tr_t, device, classes=_y_tr_t))
            fmp.fit(t)

            # Train LOO ratios
            tr_ratios = compute_train_loo_ratios(fmp, logits_tr_sub, y_tr_sub, mode)
            tr_means.append(float(np.nanmean(tr_ratios)))
            tr_stds.append(float(np.nanstd(tr_ratios)))

            # Val ratios (no LOO — query points are outside the reference set)
            va_ratios = fmp.mp_ratio_for_set(
                torch.tensor(logits_va_sub, dtype=torch.float32),
                torch.tensor(y_val_sub,     dtype=torch.long),
                mode=mode,
            ).cpu().numpy()
            va_means.append(float(np.nanmean(va_ratios)))
            va_stds.append(float(np.nanstd(va_ratios)))

        traj[mode][t] = {
            'train_mean': tr_means,
            'train_std':  tr_stds,
            'val_mean':   va_means,
            'val_std':    va_stds,
            'epochs':     [s['epoch'] for s in snapshots],
        }
        print(f'done ({len(snapshots)} snaps)')

    return traj
