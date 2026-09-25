"""
grokking_analysis.py
====================
Manages grokking experiments: training dynamics where a model first memorises
(high train acc, low val acc), then suddenly generalises ("groks").

Reference
---------
Power et al. (2022). Grokking: Generalization Beyond Overfitting on
Small Algorithmic Datasets. arXiv:2201.02177.

All outputs are written to:
    outputs/Magnitude_Potential/grokking/<experiment_name>/

Directory layout per experiment
--------------------------------
    snapshots.pt   – list of snapshot dicts from train_with_snapshots()
    splits.pt      – {'train_idx', 'val_idx'} as tensors
    config.json    – hyperparameters used for this run

Public API
----------
GrokkingConfig         – dataclass holding all hyperparameters
run_grokking           – full pipeline: split → train → save → return
load_grokking          – reload saved experiment
has_grokking           – check if experiment exists on disk
make_splits            – produce train/val index splits
detect_grokking        – find memorisation epoch and grokking epoch
print_grokking_summary – formatted summary table
has_mp_traj            – check if MP trajectory cache exists
save_mp_traj           – persist MP trajectory to disk
load_mp_traj           – reload MP trajectory from disk
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split as _sklearn_split

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from paths import GROKKING_DATA_DIR, GROKKING_FIG_DIR
from magnitude import similarity_inverse, similarity_vector, weightof_points
from magnitude_potential import FittedMagnitudePotential


# ── Config ─────────────────────────────────────────────────────────────────────

@dataclass
class GrokkingConfig:
    """
    Hyperparameters for one grokking experiment run.

    Parameters
    ----------
    name           : str   – experiment identifier, used as sub-directory name
    epochs         : int   – total training epochs (grokking needs many: 5k–50k)
    lr             : float – learning rate
    weight_decay   : float – L2 regularisation via AdamW (key for grokking; try 1e-2)
    snapshot_every : int   – save logits + weights every N epochs (and epoch 0 + final)
    train_frac     : float – fraction of data used for training (small → faster memorisation)
                             the remaining fraction is used for validation
    seed           : int   – RNG seed for reproducibility
    """
    name:           str
    epochs:         int   = 10_000
    lr:             float = 1e-3
    weight_decay:   float = 1e-2
    snapshot_every: int   = 100
    train_frac:     float = 0.4
    seed:           int   = 0
    optimizer:      str   = 'adamw'
    loss:           str   = 'cross_entropy'


# ── Directory helpers ──────────────────────────────────────────────────────────

def config_key(config: 'GrokkingConfig') -> str:
    """
    Short deterministic string encoding all training hyperparameters.
    Used as a sub-directory so that changing any parameter creates a
    fresh cache instead of loading a stale experiment.
    """
    return (f"{config.optimizer}"
            f"_{config.loss}"
            f"_lr{config.lr:g}"
            f"_wd{config.weight_decay:g}"
            f"_ep{config.epochs}"
            f"_tf{config.train_frac:g}"
            f"_s{config.seed}")


def experiment_dir(name: str, config: 'GrokkingConfig | None' = None) -> Path:
    """Return (and create) the output directory for this experiment."""
    d = GROKKING_DATA_DIR / name / config_key(config) if config is not None \
        else GROKKING_DATA_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def fig_dir(name: str, config: 'GrokkingConfig | None' = None) -> Path:
    """Return (and create) the figures directory for this experiment."""
    d = GROKKING_FIG_DIR / name / config_key(config) if config is not None \
        else GROKKING_FIG_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── Data splits ────────────────────────────────────────────────────────────────

def make_splits(X, y, train_frac=0.4, seed=0):
    """
    Stratified train / val split.  Val receives all points not used for training.

    Returns dict with keys 'train_idx', 'val_idx' (LongTensors).
    """
    y_np    = y.cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
    all_idx = np.arange(len(y_np))

    train_idx, val_idx = _sklearn_split(
        all_idx, train_size=train_frac, random_state=seed, stratify=y_np)

    return {
        'train_idx': torch.tensor(train_idx, dtype=torch.long),
        'val_idx':   torch.tensor(val_idx,   dtype=torch.long),
    }


# ── Save / load ────────────────────────────────────────────────────────────────

def has_grokking(name: str, config: 'GrokkingConfig | None' = None) -> bool:
    """Return True if a completed experiment with these parameters is saved on disk."""
    return (experiment_dir(name, config) / 'snapshots.pt').exists()


def save_grokking(name: str, snapshots: list, splits: dict, config: GrokkingConfig):
    """Persist all experiment artefacts under GROKKING_DATA_DIR/<name>/<config_key>/."""
    d = experiment_dir(name, config)
    torch.save(snapshots, d / 'snapshots.pt')
    torch.save(splits,    d / 'splits.pt')
    with open(d / 'config.json', 'w') as f:
        json.dump({
            'name':           config.name,
            'epochs':         config.epochs,
            'lr':             config.lr,
            'weight_decay':   config.weight_decay,
            'snapshot_every': config.snapshot_every,
            'train_frac':     config.train_frac,
            'seed':           config.seed,
            'optimizer':      config.optimizer,
            'loss':           config.loss,
        }, f, indent=2)
    n_snaps = len(snapshots)
    ep0, ep1 = snapshots[0]['epoch'], snapshots[-1]['epoch']
    print(f'[grokking] Saved "{name}": {n_snaps} snapshots '
          f'(epochs {ep0}..{ep1})  →  {d}')


def load_grokking(name: str, config: 'GrokkingConfig | None' = None):
    """
    Load a saved grokking experiment.

    Returns
    -------
    snapshots   : list[dict]
    splits      : dict  {'train_idx', 'val_idx'}
    config_dict : dict
    """
    d         = experiment_dir(name, config)
    snapshots = torch.load(d / 'snapshots.pt', map_location='cpu')
    splits    = torch.load(d / 'splits.pt',    map_location='cpu')
    with open(d / 'config.json') as f:
        config_dict = json.load(f)
    ep0, ep1 = snapshots[0]['epoch'], snapshots[-1]['epoch']
    print(f'[grokking] Loaded "{name}": {len(snapshots)} snapshots '
          f'(epochs {ep0}..{ep1})')
    return snapshots, splits, config_dict


# ── Main pipeline ──────────────────────────────────────────────────────────────

def run_grokking(config: GrokkingConfig, X, y, model_cls, model_kwargs, device=None):
    """
    Full grokking pipeline with smart resume support.

    Behaviour
    ---------
    - No saved experiment   → fresh training from scratch.
    - Saved, epochs ≥ requested → load and return immediately (no training).
    - Saved, epochs < requested → resume from the last checkpoint and train
      the remaining epochs, then re-save.

    Parameters
    ----------
    config      : GrokkingConfig
    X           : tensor [N, D]
    y           : tensor [N]
    model_cls   : class   – e.g. MLPToyClassifier
    model_kwargs: dict    – constructor kwargs, e.g. {'d': 2, 'k': 3}
    device      : torch.device or None

    Returns
    -------
    model     : trained nn.Module (eval mode)
    snapshots : list[dict]
    splits    : dict
    """
    from prepare_datsets import DEVICE as _DEVICE
    from train import train_with_snapshots
    if device is None:
        device = _DEVICE

    if has_grokking(config.name, config):
        existing_snaps, splits, _ = load_grokking(config.name, config)
        last_epoch = existing_snaps[-1]['epoch']

        if last_epoch >= config.epochs:
            kept = [s for s in existing_snaps if s['epoch'] <= config.epochs]
            if not kept:
                kept = existing_snaps[:1]
            model = model_cls(**model_kwargs)
            model.load_state_dict(kept[-1]['model_state_dict'])
            model.to(device).eval()
            print(f'[grokking] "{config.name}" loaded ep 0..{kept[-1]["epoch"]} '
                  f'({len(kept)} snapshots) from saved run up to ep {last_epoch}.')
            return model, kept, splits

        remaining = config.epochs - last_epoch
        print(f'[grokking] "{config.name}"  resuming from ep {last_epoch} '
              f'→ ep {config.epochs}  ({remaining} epochs remaining)')

        ti, vi = splits['train_idx'], splits['val_idx']
        X_train, y_train = X[ti], y[ti]
        X_val,   y_val   = X[vi], y[vi]

        model = model_cls(**model_kwargs)
        model.load_state_dict(existing_snaps[-1]['model_state_dict'])

        t0 = time.perf_counter()
        model, new_snaps = train_with_snapshots(
            model, X_train, y_train,
            X_val=X_val,  y_val=y_val,
            X_test=X_val, y_test=y_val,
            epochs=remaining,
            lr=config.lr,
            weight_decay=config.weight_decay,
            device=device,
            snapshot_every=config.snapshot_every,
            epoch_offset=last_epoch,
            optimizer=config.optimizer,
            loss=config.loss,
        )
        elapsed = time.perf_counter() - t0
        print(f'[grokking] Continuation done in {elapsed:.1f}s')

        all_snaps = existing_snaps + new_snaps[1:]
        save_grokking(config.name, all_snaps, splits, config)
        return model, all_snaps, splits

    splits = make_splits(X, y, train_frac=config.train_frac, seed=config.seed)

    ti, vi = splits['train_idx'], splits['val_idx']
    X_train, y_train = X[ti], y[ti]
    X_val,   y_val   = X[vi], y[vi]

    print(f'[grokking] "{config.name}"  train={len(ti)}  val={len(vi)}')
    print(f'           epochs={config.epochs}  lr={config.lr}  '
          f'wd={config.weight_decay}  snap_every={config.snapshot_every}')

    torch.manual_seed(config.seed)
    model = model_cls(**model_kwargs)

    t0 = time.perf_counter()
    model, snapshots = train_with_snapshots(
        model, X_train, y_train,
        X_val=X_val,  y_val=y_val,
        X_test=X_val, y_test=y_val,
        epochs=config.epochs,
        lr=config.lr,
        weight_decay=config.weight_decay,
        device=device,
        snapshot_every=config.snapshot_every,
        optimizer=config.optimizer,
        loss=config.loss,
    )
    elapsed = time.perf_counter() - t0
    print(f'[grokking] Training done in {elapsed:.1f}s')

    save_grokking(config.name, snapshots, splits, config)
    return model, snapshots, splits


# ── MP trajectory cache ─────────────────────────────────────────────────────

def _mp_traj_path(name: str, epochs: int, t_values: list, mode: str,
                  config: 'GrokkingConfig | None' = None) -> Path:
    """Path for a cached MP ratio trajectory file."""
    t_str = '_'.join(str(t) for t in sorted(t_values))
    return experiment_dir(name, config) / f'mp_traj_ep{epochs}_t{t_str}_mode_{mode}.pt'


def has_mp_traj(name: str, epochs: int, t_values: list,
                mode: str = 'global_ratio',
                config: 'GrokkingConfig | None' = None) -> bool:
    """Return True if a cached MP trajectory exists for these parameters."""
    return _mp_traj_path(name, epochs, t_values, mode, config).exists()


def save_mp_traj(name: str, epochs: int, mp_traj: dict,
                 sub_epochs, t_values: list, mode: str = 'global_ratio',
                 config: 'GrokkingConfig | None' = None):
    """
    Cache the MP ratio trajectory computed over training snapshots.

    Parameters
    ----------
    mp_traj    : dict  {t_value: {'train_mean': list, 'val_mean': list}}
    sub_epochs : array of epoch numbers corresponding to each entry
    config     : GrokkingConfig – when supplied the file lives in the config-keyed subdir
    """
    path = _mp_traj_path(name, epochs, t_values, mode, config)
    torch.save({'mp_traj': mp_traj, 'sub_epochs': sub_epochs}, path)
    print(f'[grokking] Saved mp_traj  → {path.name}')


def load_mp_traj(name: str, epochs: int, t_values: list,
                 mode: str = 'global_ratio',
                 config: 'GrokkingConfig | None' = None):
    """
    Load a cached MP ratio trajectory.

    Returns
    -------
    mp_traj    : dict
    sub_epochs : np.ndarray
    """
    data = torch.load(_mp_traj_path(name, epochs, t_values, mode, config),
                      map_location='cpu')
    print(f'[grokking] Loaded mp_traj  ({len(data["sub_epochs"])} points, mode={mode})')
    return data['mp_traj'], np.array(data['sub_epochs'])


# ── Analysis helpers ───────────────────────────────────────────────────────────

def detect_grokking(snapshots, threshold=0.95):
    """
    Identify the memorisation epoch (train_acc ≥ threshold) and the
    grokking epoch (val_acc ≥ threshold, after memorisation).

    Returns
    -------
    mem_epoch  : int or None
    grok_epoch : int or None
    """
    mem_epoch  = None
    grok_epoch = None
    for s in snapshots:
        if mem_epoch is None and s['train_acc'] >= threshold:
            mem_epoch = s['epoch']
        if mem_epoch is not None and s['val_acc'] is not None and s['val_acc'] >= threshold:
            grok_epoch = s['epoch']
            break
    return mem_epoch, grok_epoch


def print_grokking_summary(snapshots, config_dict=None, threshold=0.95):
    """Print a compact summary: key epochs, final accuracies, weight norm range."""
    epochs     = [s['epoch']       for s in snapshots]
    train_accs = [s['train_acc']   for s in snapshots]
    val_accs   = [s['val_acc']     for s in snapshots if s['val_acc'] is not None]
    wnorms     = [s['weight_norm'] for s in snapshots]

    mem_ep, grok_ep = detect_grokking(snapshots, threshold)

    W = 60
    print('=' * W)
    if config_dict:
        print(f'  Experiment : {config_dict.get("name", "?")}')
        print(f'  Epochs     : {config_dict.get("epochs")}   '
              f'lr={config_dict.get("lr")}   wd={config_dict.get("weight_decay")}')
        print(f'  Splits     : train={config_dict.get("train_frac")}  '
              f'val={1.0 - config_dict.get("train_frac", 0):.2f}')
    print(f'  Snapshots  : {len(snapshots)}  (ep {epochs[0]}..{epochs[-1]})')
    print('-' * W)
    s_last = snapshots[-1]
    print(f'  Final train acc  : {s_last["train_acc"]:.4f}')
    if s_last['val_acc'] is not None:
        print(f'  Final val acc    : {s_last["val_acc"]:.4f}')
    if s_last['val_loss'] is not None:
        print(f'  Final val loss   : {s_last["val_loss"]:.4f}')
    print(f'  Weight norm      : {wnorms[0]:.3f} → {wnorms[-1]:.3f}  '
          f'(peak {max(wnorms):.3f})')
    print('-' * W)
    if mem_ep is not None:
        print(f'  Memorisation epoch : {mem_ep}')
    else:
        print(f'  Memorisation epoch : not reached (threshold={threshold})')
    if grok_ep is not None:
        print(f'  Grokking epoch     : {grok_ep}')
        if mem_ep is not None:
            print(f'  Grokking delay     : {grok_ep - mem_ep} epochs')
    else:
        print(f'  Grokking epoch     : not detected (threshold={threshold})')
    print('=' * W)


# ── MP computation helpers ──────────────────────────────────────────────────────

def compute_train_loo_ratios(fmp, logits_np, y_np, mode):
    """
    Per-point MP ratio for training points with LOO correction.

    fmp  : FittedMagnitudePotential already fitted at scale t.
    mode : 'global_ratio' | 'outclass_ratio'

    Weight reuse:
      outclass_ratio → w_outclass[c] is constant (LOO never touches the
          out-class set). Precomputed once per class from fmp; only the
          in-class LOO weight is recomputed per point.
      global_ratio   → the LOO global set loses the query point each time,
          so w_global changes per point and cannot be precomputed.

    Returns ratios : np.ndarray [N]
    """
    import numpy as np
    import torch
    from magnitude_potential import MagnitudePotential

    _mp    = fmp._mp
    t      = fmp.t
    device = fmp.device
    X_tr   = torch.tensor(logits_np, dtype=torch.float32).to(device)
    ratios = np.empty(len(y_np))

    for c in np.unique(y_np):
        idx_c = np.where(y_np == c)[0]

        if mode == 'outclass_ratio':
            X_out = fmp.X_outclass[c]
            w_out = fmp.w_outclass[c]

        for i in idx_c:
            xi = X_tr[i:i+1]

            X_in  = fmp.X_inclass[c]
            match = (X_in == xi).all(dim=1).nonzero(as_tuple=True)[0]
            if match.numel() > 0:
                keep     = torch.ones(len(X_in), dtype=torch.bool, device=device)
                keep[match[0]] = False
                X_in_loo = X_in[keep]
            else:
                X_in_loo = X_in
            w_in_loo = _mp._weights(X_in_loo, t)
            pot_in   = MagnitudePotential._eval_potential(xi, X_in_loo, w_in_loo, t)

            if mode == 'outclass_ratio':
                pot_den = MagnitudePotential._eval_potential(xi, X_out, w_out, t)
            else:
                X_all   = fmp.X_global
                match_g = (X_all == xi).all(dim=1).nonzero(as_tuple=True)[0]
                if match_g.numel() > 0:
                    keep_g    = torch.ones(len(X_all), dtype=torch.bool, device=device)
                    keep_g[match_g[0]] = False
                    X_all_loo = X_all[keep_g]
                else:
                    X_all_loo = X_all
                w_all_loo = _mp._weights(X_all_loo, t)
                pot_den   = MagnitudePotential._eval_potential(xi, X_all_loo, w_all_loo, t)

            ratios[i] = float((pot_in / (pot_den + 1e-8)).item())

    return ratios


def compute_train_loo_ratios_fast(logits_np, y_np, t, mode, device,
                                   S_inv_inclass=None, S_inv_global=None,
                                   w_outclass=None, X_outclass=None):
    """
    Efficient LOO MP ratios using the closed-form identity:

        phi_loo(x_r | X_c\\{x_r}) = 1 - w_X(x_r) / [S_X^{-1}]_{rr}

    Inverses are computed via similarity_inverse() (same regularised logic as
    weightof_points) and returned so callers can reuse them across modes at the
    same (snapshot, t).

    The identity applies where x_r is inside the reference set:
      - global_ratio  : in-class LOO (numerator) + global LOO (denominator)
      - outclass_ratio: in-class LOO (numerator); outclass denominator uses
                        regular weights (x_r is never in its out-class set)

    Parameters
    ----------
    logits_np     : np.ndarray [N, K]
    y_np          : np.ndarray [N]
    t             : float
    mode          : 'global_ratio' | 'outclass_ratio'
    device        : torch.device
    S_inv_inclass : dict {c: Tensor [N_c, N_c]} or None  – pass to reuse
    S_inv_global  : Tensor [N, N] or None                – pass to reuse
    w_outclass    : dict {c: Tensor [N_out_c]} or None   – pass to reuse
    X_outclass    : dict {c: Tensor [N_out_c, K]} or None

    Returns
    -------
    ratios       : Tensor [N] on device
    S_inv_inclass, S_inv_global, w_outclass, X_outclass
    """
    X_tr    = torch.tensor(logits_np, dtype=torch.float32).to(device)
    classes = np.unique(y_np)
    ratios  = torch.zeros(len(y_np), device=device)

    idx_t = {c: torch.tensor(np.where(y_np == c)[0], device=device) for c in classes}

    if S_inv_inclass is None:
        S_inv_inclass = {c: similarity_inverse(X_tr[idx_t[c]], device, t=t)
                         for c in classes}

    if mode == 'global_ratio' and S_inv_global is None:
        S_inv_global = similarity_inverse(X_tr, device, t=t)

    if mode == 'outclass_ratio' and w_outclass is None:
        w_outclass = {}
        X_outclass = {}
        for c in classes:
            mask          = y_np != c
            X_out_c       = X_tr[torch.tensor(np.where(mask)[0], device=device)]
            w_outclass[c] = weightof_points(X_out_c, device, t=t).float()
            X_outclass[c] = X_out_c

    for c in classes:
        idx_c  = idx_t[c]
        X_c    = X_tr[idx_c]
        phi_in = FittedMagnitudePotential.loo_potentials_from_inverse(S_inv_inclass[c])

        if mode == 'global_ratio':
            phi_den = FittedMagnitudePotential.loo_potentials_from_inverse(
                          S_inv_global)[idx_c]
        else:
            sim_out = similarity_vector(X_outclass[c], X_c, t=t).float()
            phi_den = w_outclass[c] @ sim_out

        ratios[idx_c] = phi_in / (phi_den + 1e-8)

    return ratios, S_inv_inclass, S_inv_global, w_outclass, X_outclass


def load_best_mp_traj_cache(name: str, config: 'GrokkingConfig',
                             t_values: list, mode: str):
    """
    Find the best existing MP trajectory cache file for *mode*.

    Accepts any file whose cached T set is a **subset** of *t_values*,
    so that adding new T values reuses existing work instead of discarding it.
    Among valid files, prefers the one with the most cached epochs.

    Returns
    -------
    traj       : dict  {t: {'train_mean': list, 'val_mean': list}}
    epochs     : list[int]
    t_cached   : set[float]    – T values present in the loaded file
    """
    import re as _re
    import torch as _torch

    _dir = experiment_dir(name, config)
    best = None

    _want = set(t_values)
    for _f in sorted(_dir.glob(f'mp_traj_ep*_mode_{mode}.pt'),
                     key=lambda p: int(_re.search(r'ep(\d+)', p.name).group(1)),
                     reverse=True):
        _t_str  = _re.search(r'_t([\d._]+)_mode', _f.name).group(1)
        _t_file = set(float(x) for x in _t_str.split('_'))
        _t_use  = _t_file & _want
        if not _t_use:
            continue
        _d      = _torch.load(_f, map_location='cpu')
        _traj   = {t: dict(_d['mp_traj'][t]) for t in _t_use}
        _epochs = list(_d['sub_epochs'])
        if best is None or len(_t_use) > len(best[2]) or \
                (len(_t_use) == len(best[2]) and len(_epochs) > len(best[1])):
            best = (_traj, _epochs, _t_use)
        if _t_use == _want:
            break

    if best is None:
        return {}, [], set()
    return best


def detect_early_sign(sub_epochs, val_means, skip_frac: float = 0.05) -> int:
    """
    Epoch of the val MP ratio minimum after the initial spike.

    The rise that follows is the earliest detectable grokking signal in MP
    ratio space — typically precedes the val-accuracy grokking epoch.

    Parameters
    ----------
    sub_epochs : array-like  – epoch numbers corresponding to val_means
    val_means  : array-like  – mean val MP ratio at each epoch
    skip_frac  : float       – fraction of snapshots to skip at the start

    Returns int : epoch number at the trough
    """
    import numpy as np
    n     = len(val_means)
    start = max(1, int(n * skip_frac))
    arr   = np.array(val_means)
    idx   = start + int(np.argmin(arr[start:]))
    return int(sub_epochs[idx])
