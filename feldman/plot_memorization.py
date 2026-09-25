"""
plot_memorization.py
====================
Plotting utilities for the Feldman & Zhang (2020) vs MP ratio comparison.

All functions write figures to `out_dir` and close them; they are designed
to be called from the cifar100_feldman_mp_*.ipynb notebooks.

File names include method, t, and k so outputs from different notebooks
never collide.

Functions
---------
plot_scatter(tr_mem, mp_ratio, t, out_dir, method, k)
    Scatter plot: Feldman score (x) vs MP ratio (y) for all points.

plot_binned(tr_mem, mp_ratio, t, out_dir, method, k, n_bins)
    Binned mean ± std of MP ratio as a function of Feldman score.

plot_multi_t(mp_ratios_dict, tr_mem, out_dir, method, k)
    Binned trend lines for all t values on one axes.

plot_image_grid(indices, title, images, labels, tr_mem, mp_ratio, t, out_dir, fname)
    Image grid annotated with Feldman score and MP ratio per sample.

plot_comparison_grid(feldman_idx, mp_idx, images, labels, tr_mem, mp_ratio, t,
                     out_dir, method, k, k_show)
    Calls plot_image_grid three times: top Feldman, low MP, overlap.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import spearmanr, linregress

# ── display helper: renders inline in Jupyter, no-ops otherwise ───────────────
try:
    from IPython.display import display as _ipy_display
    def _show(fig):
        _ipy_display(fig)
except ImportError:
    def _show(fig):
        pass


# ── Scatter ───────────────────────────────────────────────────────────────────

def plot_scatter(tr_mem, mp_ratio, t, out_dir, method='', k=500):
    """Scatter of all points: Feldman score vs MP ratio."""
    out_dir = Path(out_dir)
    mask    = np.isfinite(mp_ratio)
    sp_r, _ = spearmanr(tr_mem[mask], mp_ratio[mask])

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    ax.scatter(tr_mem[mask], mp_ratio[mask], s=1.5, alpha=0.20,
               color='#2471a3', rasterized=True)
    ax.set_aspect('equal')
    ax.set_xlabel('Feldman memorization score', fontsize=14)
    ax.set_ylabel(f'MP ratio  (t={t})', fontsize=14)
    ax.set_title(f'CIFAR-100 — Spearman r = {sp_r:.3f}', fontsize=14)
    ax.tick_params(labelsize=13)
    _tag  = f'_{method}' if method else ''
    _stem = f'scatter{_tag}_t{t}_k{k}'
    fig.savefig(out_dir / f'{_stem}.png', dpi=150, bbox_inches='tight')
    _show(fig)
    plt.close(fig)
    print(f'  {_stem}.png')


# ── Scatter with linear fit ───────────────────────────────────────────────────

def plot_scatter_fit(tr_mem, mp_ratio, t, out_dir, method='', k=500):
    """Scatter of all points with OLS linear fit overlay."""
    out_dir = Path(out_dir)
    mask    = np.isfinite(mp_ratio)
    sp_r, _ = spearmanr(tr_mem[mask], mp_ratio[mask])
    slope, intercept, r_val, _, _ = linregress(tr_mem[mask], mp_ratio[mask])

    _x_line = np.array([0.0, 1.0])
    _y_line = slope * _x_line + intercept

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    ax.scatter(tr_mem[mask], mp_ratio[mask], s=1.5, alpha=0.15,
               color='#2471a3', rasterized=True)
    ax.plot(_x_line, _y_line, color='#e74c3c', lw=2,
            label=f'OLS  (slope={slope:.3f},  $R^2$={r_val**2:.3f})')
    ax.set_aspect('equal')
    ax.set_xlabel('Feldman memorization score', fontsize=14)
    ax.set_ylabel(f'MP ratio  (t={t})', fontsize=14)
    ax.set_title(f'CIFAR-100 — Spearman r = {sp_r:.3f}', fontsize=14)
    ax.legend(fontsize=12, framealpha=0.9)
    ax.tick_params(labelsize=13)
    _tag  = f'_{method}' if method else ''
    _stem = f'scatter_fit{_tag}_t{t}_k{k}'
    fig.savefig(out_dir / f'{_stem}.png', dpi=150, bbox_inches='tight')
    _show(fig)
    plt.close(fig)
    print(f'  {_stem}.png')


# ── Binned trend (single t) ───────────────────────────────────────────────────

def plot_binned(tr_mem, mp_ratio, t, out_dir, method='', k=500, n_bins=25):
    """Mean ± std of MP ratio binned by Feldman score."""
    out_dir = Path(out_dir)
    mask    = np.isfinite(mp_ratio)
    bins    = np.linspace(0, 1, n_bins + 1)
    centres, means, stds = [], [], []

    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = mask & (tr_mem >= lo) & (tr_mem < hi)
        if sel.sum() < 5:
            continue
        centres.append(0.5 * (lo + hi))
        means.append(mp_ratio[sel].mean())
        stds.append(mp_ratio[sel].std())

    centres, means, stds = map(np.array, [centres, means, stds])
    sp_r, _ = spearmanr(tr_mem[mask], mp_ratio[mask])

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    ax.plot(centres, means, color='#2471a3', lw=2.2)
    ax.fill_between(centres, means - stds, means + stds,
                    color='#2471a3', alpha=0.18)
    ax.axhline(1.0, color='#aaa', lw=1, ls='--')
    ax.set_aspect('equal')
    ax.set_xlabel('Feldman memorization score', fontsize=14)
    ax.set_ylabel(f'Mean MP ratio  (t={t})', fontsize=14)
    ax.set_title(f'CIFAR-100 — MP ratio vs. Feldman score  '
                 f'(Spearman r={sp_r:.3f})', fontsize=14)
    ax.text(0.02, 0.97, f'Spearman r = {sp_r:.3f}',
            transform=ax.transAxes, va='top', fontsize=14, color='#333')
    ax.tick_params(labelsize=13)
    _tag  = f'_{method}' if method else ''
    _stem = f'binned{_tag}_t{t}_k{k}'
    fig.savefig(out_dir / f'{_stem}.png', dpi=150, bbox_inches='tight')
    _show(fig)
    plt.close(fig)
    print(f'  {_stem}.png')


# ── Binned trend (all t values) ───────────────────────────────────────────────

def plot_multi_t(mp_ratios_dict, tr_mem, out_dir, method='', k=500, n_bins=25):
    """One binned trend line per t value on shared axes."""
    out_dir = Path(out_dir)
    bins    = np.linspace(0, 1, n_bins + 1)
    centres = np.array([0.5 * (lo + hi) for lo, hi in zip(bins[:-1], bins[1:])])
    colors  = ['#26c6da', '#42a5f5', '#2271b3', '#7b52ab', '#ab47bc',
               '#e57373', '#ffb74d', '#aed581']

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    for (_t, ratio), col in zip(mp_ratios_dict.items(), colors):
        mask  = np.isfinite(ratio)
        means = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = mask & (tr_mem >= lo) & (tr_mem < hi)
            means.append(ratio[sel].mean() if sel.sum() >= 5 else np.nan)
        sp_r, _ = spearmanr(tr_mem[mask], ratio[mask])
        ax.plot(centres, means, color=col, lw=2,
                label=f't={_t}  (r={sp_r:.2f})')

    ax.axhline(1.0, color='#ccc', lw=1, ls='--')
    ax.set_aspect('equal')
    ax.set_xlabel('Feldman memorization score', fontsize=14)
    ax.set_ylabel('Mean MP ratio', fontsize=14)
    ax.set_title('MP ratio vs. Feldman memorization — CIFAR-100', fontsize=14)
    ax.legend(fontsize=13, framealpha=0.9, ncol=2)
    ax.tick_params(labelsize=13)
    _tag  = f'_{method}' if method else ''
    _stem = f'binned_multi_t{_tag}_k{k}'
    fig.savefig(out_dir / f'{_stem}.png', dpi=150, bbox_inches='tight')
    _show(fig)
    plt.close(fig)
    print(f'  {_stem}.png')


# ── Image grid ────────────────────────────────────────────────────────────────

def plot_image_grid(indices, title, images, labels, tr_mem, mp_ratio, t,
                    out_dir, fname, n_show=40):
    """
    Grid of CIFAR-100 images for the given indices.
    Each image annotated with its Feldman score and MP ratio.

    Parameters
    ----------
    images : np.ndarray [50000, 32, 32, 3] uint8
    labels : np.ndarray [50000]
    """
    out_dir = Path(out_dir)
    n_show  = min(n_show, len(indices))
    cols    = 8
    rows    = int(np.ceil(n_show / cols))

    fig = plt.figure(figsize=(cols * 2.2, rows * 3.4))
    fig.subplots_adjust(hspace=0.35, wspace=0.05, top=0.92)
    fig.suptitle(title, fontsize=15, fontweight='bold')

    for i, idx in enumerate(indices[:n_show]):
        ax = fig.add_subplot(rows, cols, i + 1)
        ax.imshow(images[idx])
        mp_str = f'{mp_ratio[idx]:.2f}' if np.isfinite(mp_ratio[idx]) else 'n/a'
        ax.set_title(f'mem={tr_mem[idx]:.2f}\nmp ratio={mp_str}',
                     fontsize=14, pad=3)
        ax.axis('off')

    fig.savefig(out_dir / fname, dpi=150, bbox_inches='tight')
    _show(fig)
    plt.close(fig)
    print(f'  {fname}')


# ── Comparison grid (top Feldman / low MP / overlap) ─────────────────────────

def plot_comparison_grid(feldman_idx, mp_idx, images, labels,
                         tr_mem, mp_ratio, t, out_dir,
                         method='', k=500, k_show=32):
    """
    Three grids: top-k memorized (Feldman), bottom-k MP ratio, overlap.
    """
    out_dir = Path(out_dir)
    _tag    = f'_{method}' if method else ''
    overlap_set = set(feldman_idx.tolist()) & set(mp_idx.tolist())
    overlap_idx = np.array(list(overlap_set))

    # Reorder so overlap samples appear first in each grid
    _f_overlap = [i for i in feldman_idx if i in overlap_set]
    _f_rest    = [i for i in feldman_idx if i not in overlap_set]
    feldman_idx_disp = np.array(_f_overlap + _f_rest)

    _m_overlap = [i for i in mp_idx if i in overlap_set]
    _m_rest    = [i for i in mp_idx if i not in overlap_set]
    mp_idx_disp = np.array(_m_overlap + _m_rest)

    plot_image_grid(feldman_idx_disp,
                    f'Top-{k_show} most memorized (Feldman) — overlap first',
                    images, labels, tr_mem, mp_ratio, t, out_dir,
                    f'grid_feldman_top{k_show}{_tag}_t{t}_k{k}.png', n_show=k_show)

    plot_image_grid(mp_idx_disp,
                    f'Bottom-{k_show} MP ratio  (t={t}) — overlap first',
                    images, labels, tr_mem, mp_ratio, t, out_dir,
                    f'grid_low_mp_top{k_show}{_tag}_t{t}_k{k}.png', n_show=k_show)

    if len(overlap_idx) > 0:
        plot_image_grid(overlap_idx,
                        f'Overlap: high Feldman AND low MP  (t={t})',
                        images, labels, tr_mem, mp_ratio, t, out_dir,
                        f'grid_overlap{_tag}_t{t}_k{k}.png',
                        n_show=min(k_show, len(overlap_idx)))
    else:
        print('  No overlap samples to plot.')
