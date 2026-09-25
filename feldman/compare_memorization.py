"""
compare_memorization.py
=======================
Data loading and MP ratio computation for comparing with Feldman & Zhang (2020)
memorization scores.

Used by the notebook cifar100_feldman_mp.ipynb.

Functions
---------
load_feldman_scores(npz_path)
    Load tr_mem [50000] from the downloaded .npz, auto-downloading if absent.

load_snapshot_logits(snapshot_path, epoch='last')
    Load train_logits [50000, 100] and labels [50000] from a snapshot file.

compute_mp_ratio_fast(logits, labels, t, n_per_class, seed, device)
    LOO MP ratio via the closed-form inversion identity.
    Subsamples n_per_class per class; returns (ratios [N_sub], tr_idx [N_sub]).
    O(1) matrix inversions per class.

compute_mp_ratio_slow(logits, labels, t, n_per_class, seed, device)
    LOO MP ratio via per-point re-fitting (no closed-form).
    Same subsample strategy; returns (ratios [N_sub], tr_idx [N_sub]).
    O(N_sub) matrix inversions per class — slower, same result as fast.

compute_mp_ratio_fast_full(logits, labels, t, n_per_class, seed, device, batch_size)
    Fast closed-form LOO for the subsample + mp_ratio_for_set (test-style) for
    the remaining ~50k-N_sub points.  Returns mp_ratios [50000] — no NaNs.

compute_mp_ratio_slow_full(logits, labels, t, n_per_class, seed, device, batch_size)
    Slow per-point LOO for the subsample + mp_ratio_for_set for the rest.
    Returns mp_ratios [50000] — no NaNs.  Slower but no closed-form approximation.

top_k_memorized(tr_mem, k)      → indices of k samples with highest Feldman score
top_k_low_mp(mp_ratio, k)       → indices of k samples with lowest MP ratio
compare_sets(feldman_idx, mp_idx, tr_mem, mp_ratio) → overlap + rank-correlation dict
"""

import sys, os, urllib.request
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
from pathlib import Path
from scipy.stats import spearmanr, pearsonr

from magnitude_potential import MagnitudePotential, FittedMagnitudePotential

FELDMAN_URL = 'https://pluskid.github.io/influence-memorization/data/cifar100_infl_matrix.npz'
MP_MODE     = 'global_ratio'


# ── 1. Load Feldman scores ────────────────────────────────────────────────────

def load_feldman_scores(npz_path) -> np.ndarray:
    """
    Load tr_mem: memorization score for each of the 50k CIFAR-100 training examples.

    Returns
    -------
    tr_mem : np.ndarray, shape [50000], dtype float32
        Values in [0, 1].  Higher = more memorized.
    """
    path = Path(npz_path)
    if not path.exists():
        print(f'Downloading Feldman scores → {path} ...')
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FELDMAN_URL, path)
    data   = np.load(path, allow_pickle=True)
    tr_mem = data['tr_mem'].astype(np.float32)
    print(f'Feldman tr_mem: shape={tr_mem.shape}  '
          f'range=[{tr_mem.min():.3f}, {tr_mem.max():.3f}]  '
          f'mean={tr_mem.mean():.3f}')
    return tr_mem


# ── 2. Load logits from snapshot ─────────────────────────────────────────────

def load_snapshot_logits(snapshot_path, epoch='last'):
    """
    Load train_logits and labels from a snapshot saved by cifar100_train.py.

    Parameters
    ----------
    snapshot_path : str or Path
    epoch         : 'last' (default) or an int to select a specific epoch

    Returns
    -------
    logits : np.ndarray, shape [50000, 100], dtype float32
    labels : np.ndarray, shape [50000], dtype int64
    epoch  : int — the epoch that was loaded
    """
    snaps = torch.load(snapshot_path, map_location='cpu', weights_only=False)
    if epoch == 'last':
        snap = snaps[-1] if isinstance(snaps, list) else snaps
    else:
        snap = next(s for s in snaps if s['epoch'] == int(epoch))

    ep = snap.get('epoch', '?')
    print(f'Loaded snapshot  epoch={ep}  '
          f'tr_acc={snap.get("train_acc", 0)*100:.1f}%  '
          f'val_acc={snap.get("val_acc",  0)*100:.1f}%')

    logits = np.array(snap['train_logits'], dtype=np.float32)  # [50000, 100]
    labels = np.array(snap['labels'],       dtype=np.int64)    # [50000]
    assert len(logits) == 50000, f'Expected 50000 logits, got {len(logits)}'
    return logits, labels, ep


# ── 3a. Fast: closed-form LOO identity ───────────────────────────────────────

def compute_mp_ratio_fast(logits, labels, t, n_per_class=200, seed=0, device=None):
    """
    LOO MP ratio using the closed-form inversion identity.

    Subsamples n_per_class points per class.  For those N_sub points, computes
    the LOO MP ratio without actually removing each point: inverts the per-class
    Gram matrix once and derives all N_sub LOO values from it.

    Complexity: O(n_per_class^3) per class — vs O(n_per_class^4) for naive LOO.

    Returns
    -------
    ratios : np.ndarray [N_sub]   — per-sample LOO MP ratios
    tr_idx : np.ndarray [N_sub]   — indices into the 50k training set
    """
    from grokking.grokking_analysis import compute_train_loo_ratios_fast

    _device = device or torch.device('cpu')
    y_np    = np.asarray(labels)
    classes = np.unique(y_np)

    rng    = np.random.default_rng(seed)
    tr_idx = np.concatenate([
        rng.choice(np.where(y_np == c)[0], n_per_class, replace=False)
        for c in classes
    ])

    logits_sub = logits[tr_idx].astype(np.float32)
    y_sub      = y_np[tr_idx]

    ratios, _, _, _, _ = compute_train_loo_ratios_fast(
        logits_sub, y_sub, t, MP_MODE, _device)

    return ratios.cpu().numpy(), tr_idx


# ── 3b. Slow: per-point LOO on subsample (no closed-form) ────────────────────

def compute_mp_ratio_slow(logits, labels, t, n_per_class=200, seed=0,
                          device=None):
    """
    LOO MP ratio using per-point re-fitting (no closed-form identity).

    Subsamples n_per_class points per class.  For those N_sub points, computes
    the LOO MP ratio by re-fitting the FMP for each point — same result as fast
    but O(N_sub) matrix inversions instead of O(1).

    Returns
    -------
    ratios : np.ndarray [N_sub]   — per-sample LOO MP ratios
    tr_idx : np.ndarray [N_sub]   — indices into the 50k training set
    """
    from grokking.grokking_analysis import compute_train_loo_ratios

    _device = device or torch.device('cpu')
    y_np    = np.asarray(labels)
    classes = np.unique(y_np)

    rng    = np.random.default_rng(seed)
    tr_idx = np.concatenate([
        rng.choice(np.where(y_np == c)[0], n_per_class, replace=False)
        for c in classes
    ])

    logits_sub = logits[tr_idx].astype(np.float32)
    y_sub      = y_np[tr_idx]

    X_sub_t = torch.tensor(logits_sub, dtype=torch.float32).to(_device)
    y_sub_t = torch.tensor(y_sub,      dtype=torch.long).to(_device)
    mp  = MagnitudePotential(X_sub_t, _device, classes=y_sub_t)
    fmp = FittedMagnitudePotential(mp)
    fmp.fit(t)

    ratios_np = compute_train_loo_ratios(fmp, logits_sub, y_sub, MP_MODE)

    return ratios_np, tr_idx   # [N_sub], [N_sub]


# ── 3c. Shared helper: subsample + build FMP + eval rest ─────────────────────

def _subsample_and_build_fmp(logits, labels, t, n_per_class, seed, device):
    """Returns (tr_idx, rest_idx, logits_sub, y_sub, fmp)."""
    y_np    = np.asarray(labels)
    classes = np.unique(y_np)

    rng    = np.random.default_rng(seed)
    tr_idx = np.concatenate([
        rng.choice(np.where(y_np == c)[0], n_per_class, replace=False)
        for c in classes
    ])
    tr_idx_set = set(tr_idx.tolist())
    rest_idx   = np.array([i for i in range(len(logits)) if i not in tr_idx_set])

    logits_sub = logits[tr_idx].astype(np.float32)
    y_sub      = y_np[tr_idx]

    X_sub_t = torch.tensor(logits_sub, dtype=torch.float32).to(device)
    y_sub_t = torch.tensor(y_sub,      dtype=torch.long).to(device)
    mp  = MagnitudePotential(X_sub_t, device, classes=y_sub_t)
    fmp = FittedMagnitudePotential(mp)
    fmp.fit(t)

    return tr_idx, rest_idx, logits_sub, y_sub, fmp


def _eval_rest(fmp, logits, labels, rest_idx, device, batch_size):
    """mp_ratio_for_set for the non-reference points in batches."""
    y_np    = np.asarray(labels)
    X_rest  = torch.tensor(logits[rest_idx].astype(np.float32))
    y_rest  = torch.tensor(y_np[rest_idx], dtype=torch.long)
    out = []
    for start in range(0, len(X_rest), batch_size):
        x_b = X_rest[start:start + batch_size].to(device)
        y_b = y_rest[start:start + batch_size].to(device)
        out.append(fmp.mp_ratio_for_set(x_b, y_b, mode=MP_MODE).float().cpu().numpy())
    return np.concatenate(out)


# ── 3c. fast_full: fast closed-form LOO for reference + test-style for rest ──

def compute_mp_ratio_fast_full(logits, labels, t, n_per_class=200, seed=0,
                                device=None, batch_size=2000):
    """
    Every training point gets a valid MP ratio — no NaNs.

    - Reference subsample  (n_per_class × n_classes): fast closed-form LOO
    - Remaining ~50k-N_sub points                   : mp_ratio_for_set (test-style)

    Returns
    -------
    ratios : np.ndarray [50000]
    tr_idx : np.ndarray [N_sub]
    """
    from grokking.grokking_analysis import compute_train_loo_ratios_fast

    _device = device or torch.device('cpu')
    tr_idx, rest_idx, logits_sub, y_sub, fmp = _subsample_and_build_fmp(
        logits, labels, t, n_per_class, seed, _device)

    loo_ratios, _, _, _, _ = compute_train_loo_ratios_fast(
        logits_sub, y_sub, t, MP_MODE, _device)
    loo_ratios_np = loo_ratios.cpu().numpy()

    rest_ratios_np = _eval_rest(fmp, logits, labels, rest_idx, _device, batch_size)

    ratios = np.empty(len(logits), dtype=np.float32)
    ratios[tr_idx]   = loo_ratios_np
    ratios[rest_idx] = rest_ratios_np
    return ratios, tr_idx


# ── 3d. slow_full: slow per-point LOO for reference + test-style for rest ────

def compute_mp_ratio_slow_full(logits, labels, t, n_per_class=200, seed=0,
                                device=None, batch_size=2000):
    """
    Every training point gets a valid MP ratio — no NaNs.

    - Reference subsample  (n_per_class × n_classes): slow per-point LOO
                           (re-fits FMP each time, O(N_sub) re-fits)
    - Remaining ~50k-N_sub points                   : mp_ratio_for_set (test-style)

    Returns
    -------
    ratios : np.ndarray [50000]
    tr_idx : np.ndarray [N_sub]
    """
    from grokking.grokking_analysis import compute_train_loo_ratios

    _device = device or torch.device('cpu')
    tr_idx, rest_idx, logits_sub, y_sub, fmp = _subsample_and_build_fmp(
        logits, labels, t, n_per_class, seed, _device)

    loo_ratios_np = compute_train_loo_ratios(fmp, logits_sub, y_sub, MP_MODE)

    rest_ratios_np = _eval_rest(fmp, logits, labels, rest_idx, _device, batch_size)

    ratios = np.empty(len(logits), dtype=np.float32)
    ratios[tr_idx]   = loo_ratios_np
    ratios[rest_idx] = rest_ratios_np
    return ratios, tr_idx


# ── 4 & 5. Select top-k / bottom-k ───────────────────────────────────────────

def top_k_memorized(tr_mem: np.ndarray, k: int) -> np.ndarray:
    """Indices of k training points with the highest Feldman memorization score."""
    return np.argsort(tr_mem)[-k:][::-1]


def top_k_low_mp(mp_ratio: np.ndarray, k: int) -> np.ndarray:
    """Indices of k training points with the lowest MP ratio."""
    return np.argsort(mp_ratio)[:k]


# ── 6. Set overlap + rank correlation ────────────────────────────────────────

def compare_sets(feldman_idx: np.ndarray, mp_idx: np.ndarray,
                 tr_mem: np.ndarray, mp_ratio: np.ndarray) -> dict:
    """
    Overlap and rank correlation between the top-k Feldman set and the
    bottom-k MP ratio set.

    Returns
    -------
    dict with keys: k, overlap, jaccard, spearman_r, spearman_p, pearson_r, pearson_p
    """
    set_f  = set(feldman_idx.tolist())
    set_mp = set(mp_idx.tolist())
    inter  = set_f & set_mp
    union  = set_f | set_mp

    # Correlation over all 50k (or whatever coverage mp_ratio has)
    mask         = np.isfinite(mp_ratio)
    sp_r, sp_p   = spearmanr(tr_mem[mask], mp_ratio[mask])
    pe_r, pe_p   = pearsonr( tr_mem[mask], mp_ratio[mask])

    results = dict(
        k          = len(feldman_idx),
        overlap    = len(inter),
        jaccard    = len(inter) / len(union),
        spearman_r = float(sp_r),
        spearman_p = float(sp_p),
        pearson_r  = float(pe_r),
        pearson_p  = float(pe_p),
    )

    print('\n── Set comparison ───────────────────────────────────')
    print(f'  k                 = {results["k"]}')
    print(f'  Overlap           = {results["overlap"]} / {results["k"]}  '
          f'({results["overlap"] / results["k"] * 100:.1f}%)')
    print(f'  Jaccard           = {results["jaccard"]:.4f}')
    print(f'  Spearman r        = {results["spearman_r"]:.4f}  (p={sp_p:.2e})')
    print(f'  Pearson  r        = {results["pearson_r"]:.4f}  (p={pe_p:.2e})')
    return results
