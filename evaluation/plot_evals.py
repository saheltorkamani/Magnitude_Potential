"""
plot_evals.py
=============
All visualisation for MagnitudePotential experiments.

Grid / evaluation helpers
--------------------------
_label_to_index  – map arbitrary labels to contiguous 0-based colour indices
_make_grid       – 2D grid in original or PCA-projected space
_eval_on_grid    – evaluate magnitude_potential_ratio / magnitude_potential
                   over the full grid in batches

Plot functions
--------------
plot_risk_heatmaps              – per-class risk heatmaps + global reference
plot_ratio_scatter              – scatter of training points coloured by ratio value
plot_compare_by_top_percentages – overlap curve: MP ratio vs stability score rankings
plot_compare_multi_t            – MP ratio overlap curves for multiple t values
plot_confidence                 – logit-based stability score histograms for training points
plot_data_maps                  – Data Maps scatter: confidence vs variability; left=correctness, right=MP ratio
plot_memorization               – memorization value histogram + scatter vs MP ratio
plot_mislabel_overlap           – overlap curve + misclassified fraction in Stability ∩ MP intersection
plot_compare_stability          – MP ratio ∩ ensemble-mean and MP ratio ∩ ensemble-std overlap curves
select_layerwise_samples        – choose low-MP, high-MP, and misclassified sample indices
plot_layerwise_mp               – MP ratio trajectory per sample from input → hidden layers → logits
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.decomposition import PCA


# ── paper-quality style ───────────────────────────────────────────────────────
# Applied via plt.rc_context inside each function so global settings are unaffected.

_PAPER_RC = {
    'font.size':          11,
    'axes.titlesize':     12,
    'axes.labelsize':     11,
    'xtick.labelsize':    10,
    'ytick.labelsize':    10,
    'legend.fontsize':    10,
    'legend.framealpha':  0.9,
    'legend.edgecolor':   '0.75',
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'axes.facecolor':     'white',
    'figure.facecolor':   'white',
    'axes.grid':          True,
    'grid.color':         '#e0e0e0',
    'grid.linewidth':     0.7,
    'lines.linewidth':    2.0,
    'scatter.edgecolors': 'none',
}

# Qualitative palette (Set2 – colorblind-friendly, works in print)
_SET2 = [
    '#66c2a5', '#fc8d62', '#8da0cb', '#e78ac3',
    '#a6d854', '#ffd92f', '#e5c494', '#b3b3b3',
]

# Colormaps
_CMAP_SCORE  = 'RdYlGn'   # matches the MIA score scatter: red=low, green=high
_CMAP_RATIO  = 'RdYlGn'   # scores: red=low (boundary), green=high (typical)
_CMAP_GLOBAL = 'viridis'  # sequential for global potential


def _class_colors(color_idx):
    """Return an RGBA array for each point using _SET2, cycling if needed."""
    return np.array([mcolors.to_rgba(_SET2[i % len(_SET2)])
                     for i in color_idx])


# ── label utilities ───────────────────────────────────────────────────────────

def _label_to_index(labels):
    """
    Map arbitrary integer labels to contiguous 0-based colour indices.

    Returns
    -------
    color_idx : np.ndarray [N], int  – contiguous 0..k-1
    unique    : list[int]            – original label values, sorted
    """
    labels_cpu = labels.cpu()
    unique     = sorted(torch.unique(labels_cpu).tolist())
    lbl2idx    = {lbl: i for i, lbl in enumerate(unique)}
    color_idx  = np.array([lbl2idx[l] for l in labels_cpu.tolist()])
    return color_idx, unique


# ── grid helpers ──────────────────────────────────────────────────────────────

def _make_grid(X_np, resolution=50, margin=1.0):
    """
    Build a 2D grid for heatmap visualisation.

    If d == 2 the grid is in the original feature space.
    If d  > 2 PCA is used; the grid is in PCA space and inverse-projected
    back to d-dim so it can be fed to MagnitudePotential.

    Returns
    -------
    X_2d   : np.ndarray [N, 2]
    grid_d : np.ndarray [M, d]
    shape  : (resolution, resolution)
    extent : (x_min, x_max, y_min, y_max)
    """
    d = X_np.shape[1]
    if d == 2:
        X_2d, pca = X_np, None
    else:
        pca  = PCA(n_components=2)
        X_2d = pca.fit_transform(X_np)

    x_min, x_max = X_2d[:, 0].min() - margin, X_2d[:, 0].max() + margin
    y_min, y_max = X_2d[:, 1].min() - margin, X_2d[:, 1].max() + margin
    xs = np.linspace(x_min, x_max, resolution)
    ys = np.linspace(y_min, y_max, resolution)
    gx, gy  = np.meshgrid(xs, ys)
    grid_2d = np.column_stack([gx.ravel(), gy.ravel()])

    grid_d = pca.inverse_transform(grid_2d) if pca is not None else grid_2d
    return X_2d, grid_d, (resolution, resolution), (x_min, x_max, y_min, y_max)


def _eval_on_grid(mp, grid_t, t, class_label, mode='global_ratio', batch_size=512):
    """
    Evaluate over the full grid in chunks.

    - class_label is not None  →  magnitude_potential_ratio  (Tensor [M])
    - class_label is None      →  magnitude_potential global (Tensor [M])

    Returns np.ndarray [M].
    """
    out = []
    for start in range(0, grid_t.shape[0], batch_size):
        chunk = grid_t[start:start + batch_size]
        if class_label is None:
            vals = mp.magnitude_potential(chunk, t=t,
                                          class_label=None,
                                          loo=False)
        else:
            vals = mp.magnitude_potential_ratio(point=chunk, class_label=class_label,
                                                t=t, mode=mode, loo=False)
        out.append(vals.float())
    # single transfer off device at the end
    return torch.cat(out).cpu().numpy()


# ── heatmap plots ─────────────────────────────────────────────────────────────

def plot_risk_heatmaps(mp, X, labels, t=1.0, resolution=50,
                       device='cpu', title_prefix='',
                       class_names=None, wrong_mask=None, mode='global_ratio'):
    """
    One risk heatmap per class (magnitude_potential_ratio) plus one global
    potential reference panel.

    Per-class panels show:
        ratio = pot_class(x) / pot_global(x)
        low  →  globally dense but class-sparse  (boundary / overlap)
        high →  equally dense within class and globally  (typical member)

    Parameters
    ----------
    mp          : MagnitudePotential
    X           : torch.Tensor [N, D]
    labels      : torch.Tensor [N], long
    t           : float – magnitude scale parameter
    resolution  : int   – grid side length
    device      : torch.device or str
    title_prefix: str   – prepended to every axes title
    class_names : dict {label_int: str} or None
    wrong_mask  : np.ndarray [N] bool or None
        If provided, misclassified points are highlighted with a narrow
        black border on top of the scatter.
    mode        : str – passed to magnitude_potential_ratio
        'global_ratio'  – in-class / global
        'outclass_ratio'– in-class / out-of-class
        'additive_ratio'– average of both

    Returns
    -------
    matplotlib Figure
    """
    X_np              = X.cpu().numpy() if isinstance(X, torch.Tensor) else X
    labels_np         = labels.cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
    color_idx, unique = _label_to_index(labels)
    k                 = len(unique)
    rgba              = _class_colors(color_idx)

    X_2d, grid_d, shape, extent = _make_grid(X_np, resolution=resolution)
    grid_t = torch.tensor(grid_d, dtype=torch.float32, device=device)

    n_panels  = k + 1
    panel_w   = 4.0
    cb_kwargs = dict(fraction=0.046, pad=0.03)

    def _scatter_with_wrong(ax, X2d, rgba, wrong_mask):
        ax.scatter(X2d[:, 0], X2d[:, 1], c=rgba, s=8, alpha=0.8, linewidths=0)
        if wrong_mask is not None and wrong_mask.any():
            ax.scatter(X2d[wrong_mask, 0], X2d[wrong_mask, 1],
                       s=18, facecolors='none', edgecolors='black',
                       linewidths=0.6, alpha=0.9, zorder=5)

    with plt.rc_context(_PAPER_RC):
        fig, axes = plt.subplots(1, n_panels,
                                 figsize=(panel_w * n_panels, 4.2),
                                 constrained_layout=True)
        if n_panels == 1:
            axes = [axes]

        # ── per-class ratio panels ─────────────────────────────────────────
        for ax, c in zip(axes[:-1], unique):
            vals = _eval_on_grid(mp, grid_t, t, c, mode=mode)
            im   = ax.imshow(vals.reshape(shape), origin='lower', extent=extent,
                             aspect='auto', cmap=_CMAP_RATIO)
            class_wrong = (wrong_mask & (labels_np == c)) if wrong_mask is not None else None
            _scatter_with_wrong(ax, X_2d, rgba, class_wrong)
            name = class_names.get(c, str(c)) if class_names else str(c)
            ax.set_title(f'{title_prefix}MP Ratio – class {name}')
            ax.set_xlabel('$x_1$' if X_np.shape[1] == 2 else 'PC 1')
            ax.set_ylabel('$x_2$' if X_np.shape[1] == 2 else 'PC 2')
            plt.colorbar(im, ax=ax, label='ratio', **cb_kwargs)

        # ── global potential reference panel ──────────────────────────────
        vals_all = _eval_on_grid(mp, grid_t, t, None)
        im = axes[-1].imshow(vals_all.reshape(shape), origin='lower',
                             extent=extent, aspect='auto', cmap=_CMAP_GLOBAL)
        _scatter_with_wrong(axes[-1], X_2d, rgba, wrong_mask)
        axes[-1].set_title(f'{title_prefix}Global potential')
        axes[-1].set_xlabel('$x_1$' if X_np.shape[1] == 2 else 'PC 1')
        axes[-1].set_ylabel('$x_2$' if X_np.shape[1] == 2 else 'PC 2')
        plt.colorbar(im, ax=axes[-1], label='potential', **cb_kwargs)

        suffix = '  (○ = misclassified)' if wrong_mask is not None else ''
        fig.suptitle(f'Magnitude Potential  ($t = {t}$){suffix}', y=1.08, fontsize=13)

    return fig


# ── scatter plots ─────────────────────────────────────────────────────────────

def plot_ratio_scatter(X, labels, scores, class_names=None,
                       title='Magnitude-Potential Ratio',
                       cmap=None, score_label='ratio',
                       softmax=False, vmin=None, vmax=None):
    """
    Scatter plot of training points coloured by any per-point score.

    Points are shown in the original 2D space (d=2) or projected to
    the first two PCA components (d>2).

    Parameters
    ----------
    X            : torch.Tensor [N, D]
    labels       : torch.Tensor [N], long
    scores       : torch.Tensor or np.ndarray [N]  – per-point score values
    class_names  : dict {label_int: str} or None
    title        : str
    cmap         : str – matplotlib colormap
    score_label  : str – colorbar label
    softmax      : bool – if True, apply softmax to scores before colouring
    vmin, vmax   : float or None – colorbar limits

    Returns
    -------
    matplotlib Figure
    """
    if cmap is None:
        cmap = _CMAP_SCORE

    X_np      = X.cpu().numpy() if isinstance(X, torch.Tensor) else X
    scores_np = (scores.float().cpu().numpy()
                 if isinstance(scores, torch.Tensor)
                 else np.asarray(scores, dtype=float))

    if softmax:
        e = np.exp(scores_np - scores_np.max())
        scores_np = e / e.sum()

    X_2d = X_np if X_np.shape[1] == 2 else PCA(n_components=2).fit_transform(X_np)

    color_idx, unique = _label_to_index(labels)
    rgba              = _class_colors(color_idx)
    xy_label          = ('$x_1$', '$x_2$') if X_np.shape[1] == 2 else ('PC 1', 'PC 2')

    with plt.rc_context(_PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.0),
                                 constrained_layout=True)

        # ── left: class labels ────────────────────────────────────────────
        ax = axes[0]
        ax.scatter(X_2d[:, 0], X_2d[:, 1], c=rgba, s=22, alpha=0.8)
        handles = [
            plt.Line2D([0], [0], marker='o', color='w', linewidth=0,
                       markerfacecolor=_SET2[i % len(_SET2)], markersize=8,
                       label=class_names.get(c, f'Class {c}') if class_names else f'Class {c}')
            for i, c in enumerate(unique)
        ]
        ax.legend(handles=handles)
        ax.set_title('Class labels')
        ax.set_xlabel(xy_label[0])
        ax.set_ylabel(xy_label[1])

        # ── right: score ─────────────────────────────────────────────────
        ax = axes[1]
        sc = ax.scatter(X_2d[:, 0], X_2d[:, 1],
                        c=scores_np, cmap=cmap, vmin=vmin, vmax=vmax,
                        s=22, alpha=0.95)
        plt.colorbar(sc, ax=ax, label=score_label, fraction=0.046, pad=0.03)
        ax.set_title(score_label.capitalize())
        ax.set_xlabel(xy_label[0])
        ax.set_ylabel(xy_label[1])

        fig.suptitle(title, fontsize=13)

    return fig


# ── mislabeled overlap plot ───────────────────────────────────────────────────

def plot_mislabel_overlap(scores_a, scores_mp, wrong_mask,
                           descending_a=False, descending_mp=False,
                           t=None, title='Softmax Logit vs MP Ratio — Mislabeled Analysis',
                           score_name='Score'):
    """
    Two-panel figure examining how misclassified training points relate to the
    MIA ∩ MP ratio intersection.

    Panel 1 (left) — overlap curve (MIA ∩ MP fraction) plus a second line
      showing what fraction of that intersection consists of misclassified
      points at each threshold.  High red line → the joint flagging
      concentrates on misclassified points.

    Panel 2 (right) — recall of misclassified points: of all misclassified
      training points, what fraction does the intersection capture at each
      threshold?  Dashed diagonal = expected recall under random selection.
      A curve above the diagonal means the intersection recovers misclassified
      points more efficiently than chance.

    Parameters
    ----------
    scores_a    : array-like [N]  – raw score per training sample (e.g. confidence, memorization)
    scores_mp     : array-like [N]  – raw MP ratio score per training sample
    wrong_mask    : array-like [N] bool – True where model misclassifies the point
    descending_a : bool
    descending_mp  : bool
    title          : str

    Returns
    -------
    matplotlib Figure
    """
    scores_a = np.asarray(scores_a)
    scores_mp  = np.asarray(scores_mp)
    wrong_mask = np.asarray(wrong_mask, dtype=bool)
    N          = len(scores_a)
    total_wrong = wrong_mask.sum()

    score_dir = '↓' if descending_a else '↑'
    mp_dir    = '↓' if descending_mp  else '↑'
    dir_note  = f'({score_name}: {score_dir}, MP: {mp_dir})'

    ranked_a = np.argsort(scores_a)[::-1 if descending_a else 1]
    ranked_mp  = np.argsort(scores_mp) [::-1 if descending_mp  else 1]

    percentages      = list(range(1, 101))
    overlaps         = []   # fraction of top-p% MIA also in top-p% MP
    mislabel_fracs   = []   # fraction of intersection that are misclassified
    mislabel_recalls = []   # fraction of ALL misclassified caught by intersection

    for p in percentages:
        top_n        = max(int(p / 100 * N), 1)
        top_a_set  = set(ranked_a[:top_n].tolist())
        top_mp_set   = set(ranked_mp [:top_n].tolist())
        intersection = top_a_set & top_mp_set
        n_intersect  = len(intersection)
        n_wrong_in   = sum(wrong_mask[i] for i in intersection)

        overlaps.append(n_intersect / top_n * 100)
        mislabel_fracs.append(n_wrong_in / n_intersect * 100 if n_intersect > 0 else 0.0)
        mislabel_recalls.append(n_wrong_in / total_wrong * 100 if total_wrong > 0 else 0.0)

    _OVERLAP_CLR   = '#2171B5'   # blue
    _MISLABEL_CLR  = '#CB181D'   # red
    _BASELINE_CLR  = '#888888'

    with plt.rc_context(_PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)

        # ── left: overlap + misclassified fraction of intersection ────────
        ax = axes[0]
        # absolute % of top-p% that are both in intersection AND misclassified
        mislabel_abs = [mf / 100 * ov for mf, ov in zip(mislabel_fracs, overlaps)]
        ax.fill_between(percentages, 0, mislabel_abs,
                        color=_MISLABEL_CLR, alpha=0.35, label='Misclassified portion')
        ax.plot(percentages, overlaps, color=_OVERLAP_CLR, linewidth=2.2,
                label='Stability \u2229 MP overlap')
        ax.plot([0, 100], [0, 100], linestyle='--', color=_BASELINE_CLR,
                linewidth=1.2, label='Random baseline')
        t_str = f'  ($t = {t}$)' if t is not None else ''
        ax.set_xlabel('Top-$p$\\% threshold')
        ax.set_ylabel('Fraction of top-$p$\\% pool (\\%)')
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_title(f'Score \u2229 MP overlap & misclassified share{t_str}  {dir_note}')
        ax.legend(loc='lower right')

        # ── right: recall of misclassified points by the intersection ─────
        ax = axes[1]
        ax.plot(percentages, mislabel_recalls, color=_MISLABEL_CLR, linewidth=2.2,
                label='Intersection recall of misclassified')
        ax.plot([0, 100], [0, 100], linestyle='--', color=_BASELINE_CLR,
                linewidth=1.2, label='Random baseline')
        ax.set_xlabel('Top-$p$\\% threshold')
        ax.set_ylabel('Misclassified points captured (\\%)')
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_title(f'Recall of misclassified by Score \u2229 MP{t_str}  {dir_note}')
        ax.legend(loc='lower right')

        fig.suptitle(title, fontsize=13)

    return fig
# ── overlap / comparison plots ────────────────────────────────────────────────

def plot_compare_by_top_percentages(results, title='Softmax Logit vs MP Ratio',
                                     ax=None, score_name='Score',
                                     descending_score=False, descending_mp=False):
    """
    Plot the overlap-percentage curve from compare_by_top_percentages.

    x-axis: top-p% threshold (1–100%)
    y-axis: percentage of top-p% score samples also in top-p% MP risk ranking
    Dashed diagonal = expected overlap under random (independent) ranking.

    Parameters
    ----------
    results       : dict {float p: float overlap_fraction}
        Output of risk_comparison.compare_by_top_percentages.
    title          : str
    ax             : matplotlib Axes or None – if None a new figure is created.
    score_name     : str  – short name of the score (used in direction annotation)
    descending_score : bool – True → highest scores ranked first (↓ = descending)
    descending_mp    : bool – True → highest MP scores ranked first (↓ = descending)

    Returns
    -------
    matplotlib Figure
    """
    percentages = [p * 100 for p in sorted(results.keys())]
    overlaps    = [results[p / 100] * 100 for p in percentages]

    score_dir = '↓' if descending_score else '↑'
    mp_dir    = '↓' if descending_mp    else '↑'
    dir_note  = f'({score_name}: {score_dir}, MP: {mp_dir})'

    own_fig = ax is None

    with plt.rc_context(_PAPER_RC):
        if own_fig:
            fig, ax = plt.subplots(figsize=(7.0, 5.2))
        else:
            fig = ax.get_figure()

        ax.plot(percentages, overlaps, color='#2171B5', linewidth=2.2,
                label='MP Risk $\cap$ Score')
        ax.plot([0, 100], [0, 100], linestyle='--', color='#888888',
                linewidth=1.2, label='Random baseline')

        ax.set_xlabel('Top-$p$\% threshold')
        ax.set_ylabel('Overlap (\%)')
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_title(f'{title}  {dir_note}')
        ax.legend(loc='lower right')

        if own_fig:
            plt.tight_layout()

    return fig


def plot_compare_multi_t(scores_a, mp_scores_per_t,
                          title='Magnitude Potential vs MP Ratio — Multiple $t$ Values',
                          descending_a=False, descending_mp=False,
                          score_name='Score'):
    """
    Overlap-percentage curves for multiple magnitude scale values t on one plot.

    Parameters
    ----------
    scores_a      : array-like [N]         – raw score per sample (e.g. confidence, memorization)
    mp_scores_per_t : dict {t: array-like}   – raw MP ratio scores per t value
    title           : str
    descending_a  : bool – sort score descending before ranking
    descending_mp   : bool – sort MP scores descending before ranking
    score_name      : str  – short name used in direction annotation

    Returns
    -------
    matplotlib Figure
    """
    from risk_comparison import compare_by_top_percentages

    percentages = [p * 100 for p in [i / 100 for i in range(1, 101)]]

    score_dir = '↓' if descending_a else '↑'
    mp_dir    = '↓' if descending_mp  else '↑'
    dir_note  = f'({score_name}: {score_dir}, MP: {mp_dir})'

    # Colorblind-friendly sequential palette for t values
    t_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
                '#9467bd', '#8c564b', '#e377c2', '#bcbd22']

    with plt.rc_context(_PAPER_RC):
        fig, ax = plt.subplots(figsize=(7.0, 5.2))

        for idx, (t_val, mp_scores) in enumerate(sorted(mp_scores_per_t.items())):
            results  = compare_by_top_percentages(scores_a, mp_scores,
                                                  descending_a=descending_a,
                                                  descending_mp=descending_mp)
            overlaps = [results[p / 100] * 100 for p in percentages]
            ax.plot(percentages, overlaps, linewidth=2.2,
                    color=t_colors[idx % len(t_colors)],
                    label=f'$t = {t_val}$')

        ax.plot([0, 100], [0, 100], linestyle='--', color='#888888',
                linewidth=1.2, label='Random baseline')

        ax.set_xlabel('Top-$p$\% threshold')
        ax.set_ylabel('Overlap (\%)')
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_title(f'{title}  {dir_note}')
        ax.legend(loc='lower right')
        plt.tight_layout()

    return fig


# ── layer-wise MP trajectory plot ─────────────────────────────────────────────

def select_layerwise_samples(input_scores, wrong_mask=None, n_per_group=10):
    """
    Select sample indices for layer-wise MP trajectory plots.

    Four groups, each of up to n_per_group samples:
      - high MP + correct      : top-third    by input-space MP, correctly classified
      - high MP + misclassified: top-third    by input-space MP, misclassified
      - low  MP + correct      : bottom-third by input-space MP, correctly classified
      - low  MP + misclassified: bottom-third by input-space MP, misclassified

    Parameters
    ----------
    input_scores : array-like [N]      – MP ratio scores at the input layer
    wrong_mask   : array-like [N] bool or None
    n_per_group  : int                 – max samples per group

    Returns
    -------
    dict with keys 'high_correct', 'high_wrong', 'low_correct', 'low_wrong',
    each mapping to a (possibly empty) list of indices
    """
    input_scores = np.asarray(input_scores, dtype=float)
    N = len(input_scores)

    if wrong_mask is None:
        wrong_mask = np.zeros(N, dtype=bool)
    wrong_mask   = np.asarray(wrong_mask, dtype=bool)
    correct_mask = ~wrong_mask

    order     = np.argsort(input_scores)   # ascending
    low_pool  = order[:N // 3]
    high_pool = order[-(N // 3):]

    def _pick(pool, mask, n):
        candidates = pool[mask[pool]]
        return candidates[:n].tolist()

    return {
        'high_correct': _pick(high_pool, correct_mask, n_per_group),
        'high_wrong':   _pick(high_pool, wrong_mask,   n_per_group),
        'low_correct':  _pick(low_pool,  correct_mask, n_per_group),
        'low_wrong':    _pick(low_pool,  wrong_mask,   n_per_group),
    }


def plot_layerwise_mp(layerwise_scores, wrong_mask=None, n_per_group=20,
                      n_per_group_subplot=35,
                      title='MP Ratio Across Model Layers'):
    """
    Two figures showing how each selected training sample's MP ratio evolves
    from raw input through every intermediate layer to the final logits.

    Figure 1 — combined overview (all four groups on one axis):
      ● high MP + correct       – blue   family  (shaded per line)
      ● high MP + misclassified – purple family  (shaded per line)
      ● low  MP + correct       – red    family  (shaded per line)
      ● low  MP + misclassified – yellow family  (shaded per line)

    Figure 2 — per-group subplots (one panel per non-empty group):
      Each line is rainbow-coloured by its *final-layer* MP ratio value:
        red  → low final score   |   green → high final score
      More lines are shown (up to n_per_group_subplot per group).

    Parameters
    ----------
    layerwise_scores     : OrderedDict {layer_name: Tensor or array [N]}
    wrong_mask           : array-like [N] bool or None
    n_per_group          : int  – lines per group in the combined figure (default 20)
    n_per_group_subplot  : int  – lines per group in the subplot figure  (default 35)
    title                : str

    Returns
    -------
    (fig_combined, fig_subplots) : tuple of two matplotlib Figures
    """
    import matplotlib.cm as _cm
    import matplotlib.colors as _mcolors

    layer_names = list(layerwise_scores.keys())
    scores_mat  = np.stack(
        [np.asarray(layerwise_scores[ln], dtype=float) for ln in layer_names],
        axis=1
    )   # [N, L]
    N, L = scores_mat.shape

    if wrong_mask is None:
        wrong_mask = np.zeros(N, dtype=bool)
    wrong_mask = np.asarray(wrong_mask, dtype=bool)

    # ── x-axis labels ─────────────────────────────────────────────────────────
    x_labels = []
    for ln in layer_names:
        if ln == 'input':
            x_labels.append('Input')
        elif ln == 'output':
            x_labels.append('Output\n(logits)')
        else:
            depth = int(ln.split('_')[1]) + 1
            x_labels.append(f'Hidden {depth}')
    x = list(range(L))

    # ── group metadata ─────────────────────────────────────────────────────────
    # (key, shade-cmap, linestyle, label)
    _group_meta = [
        ('high_correct', 'Blues',    '-',  'high MP – correct'),
        ('high_wrong',   'Purples',  '--', 'high MP – misclassified'),
        ('low_correct',  'Reds',     '-',  'low MP  – correct'),
        ('low_wrong',    'YlOrBr',   '--', 'low MP  – misclassified'),
    ]

    def _shades(cmap_name, n, vmin=0.45, vmax=0.90):
        cmap = _cm.get_cmap(cmap_name)
        return [cmap(v) for v in np.linspace(vmin, vmax, max(n, 1))]

    def _rainbow_color(final_val, vmin, vmax):
        """Map final-layer score to RdYlGn: red=low, green=high."""
        cmap = _cm.get_cmap('RdYlGn')
        norm = (final_val - vmin) / (vmax - vmin + 1e-12)
        return cmap(float(np.clip(norm, 0, 1)))

    # ── shared y-axis scale ────────────────────────────────────────────────────
    # Default [0, 1]; expand symmetrically if any value falls outside.
    _global_min = float(scores_mat.min())
    _global_max = float(scores_mat.max())
    _y_lo = min(0.0, _global_min - 0.02)
    _y_hi = max(1.0, _global_max + 0.02)

    # ── Figure 1 : combined overview ──────────────────────────────────────────
    selected_combined = select_layerwise_samples(
        scores_mat[:, 0], wrong_mask, n_per_group)

    for key, _, _, label in _group_meta:
        if not selected_combined[key]:
            print(f'[plot_layerwise_mp] combined — {label}: no samples, group skipped.')

    with plt.rc_context(_PAPER_RC):
        fig_w = max(8, 2 * L)
        fig_combined, ax = plt.subplots(figsize=(fig_w, 5.5),
                                        constrained_layout=True)

        legend_added = set()
        for key, cmap_name, ls, label in _group_meta:
            idxs   = selected_combined[key]
            shades = _shades(cmap_name, len(idxs))
            for shade, idx in zip(shades, idxs):
                lbl = label if label not in legend_added else '_nolegend_'
                ax.plot(x, scores_mat[idx], color=shade, linestyle=ls,
                        linewidth=1.5, alpha=0.80, label=lbl)
                legend_added.add(label)

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel('Layer')
        ax.set_ylabel('MP ratio')
        ax.set_ylim(_y_lo, _y_hi)
        ax.set_title(title)
        ax.legend(loc='upper right', fontsize=9)

    # ── Figure 2 : per-group subplots with rainbow final-layer colouring ──────
    selected_sub = select_layerwise_samples(
        scores_mat[:, 0], wrong_mask, n_per_group_subplot)

    non_empty = [(key, cmap_name, ls, label)
                 for (key, cmap_name, ls, label) in _group_meta
                 if selected_sub[key]]

    if not non_empty:
        # nothing to show — return empty second figure
        fig_subplots, _ = plt.subplots(1, 1, figsize=(4, 3),
                                       constrained_layout=True)
        return fig_combined, fig_subplots

    n_panels = len(non_empty)
    n_cols   = min(n_panels, 2)
    n_rows   = (n_panels + n_cols - 1) // n_cols

    # Determine global final-score range for a shared rainbow scale
    all_final = np.concatenate([scores_mat[selected_sub[k], -1]
                                for k, *_ in non_empty])
    vmin_f, vmax_f = float(all_final.min()), float(all_final.max())

    panel_w = max(5, 2 * L)
    with plt.rc_context(_PAPER_RC):
        fig_subplots, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(panel_w * n_cols, 4.5 * n_rows),
            constrained_layout=True,
            squeeze=False,
        )

        for panel_i, (key, _, ls, label) in enumerate(non_empty):
            row, col = divmod(panel_i, n_cols)
            ax_s = axes[row][col]
            idxs = selected_sub[key]

            for idx in idxs:
                final_val = float(scores_mat[idx, -1])
                color     = _rainbow_color(final_val, vmin_f, vmax_f)
                ax_s.plot(x, scores_mat[idx], color=color, linestyle=ls,
                          linewidth=1.4, alpha=0.78)

            ax_s.set_xticks(x)
            ax_s.set_xticklabels(x_labels, fontsize=9)
            ax_s.set_xlabel('Layer')
            ax_s.set_ylabel('MP ratio')
            ax_s.set_ylim(_y_lo, _y_hi)
            ax_s.set_title(label, fontsize=11)

            # Colorbar showing final-score → colour mapping
            sm = plt.cm.ScalarMappable(
                cmap='RdYlGn',
                norm=_mcolors.Normalize(vmin=vmin_f, vmax=vmax_f))
            sm.set_array([])
            cb = fig_subplots.colorbar(sm, ax=ax_s, shrink=0.75, pad=0.02)
            cb.set_label('final-layer MP ratio', fontsize=8)

        # Hide any unused panels
        for panel_i in range(n_panels, n_rows * n_cols):
            row, col = divmod(panel_i, n_cols)
            axes[row][col].set_visible(False)

        fig_subplots.suptitle(title + '  [per-group]', fontsize=12, y=1.01)

    return fig_combined, fig_subplots


# ── Layerwise MP by memorization ──────────────────────────────────────────────

def plot_layerwise_mp_by_memorization(layerwise_scores, mem_scores,
                                       n_per_group=10, t=None, min_mem=None,
                                       title='MP Ratio Across Layers — by Memorization'):
    """
    Layerwise MP ratio trajectories for the most and least memorized samples.

    Two panels side-by-side:
      Left  — top-n most memorized  (red family)
      Right — top-n least memorized (blue family)

    Each trajectory line carries a small annotation box showing its
    memorization value  (e.g. "mem=0.82") placed at the midpoint layer.

    Parameters
    ----------
    layerwise_scores : OrderedDict {layer_name: array [N]}
        Output of compute_layerwise_mp_ratio / compute_mp_ratio_from_reps.
    mem_scores       : array-like [N]  – Feldman memorization values
    n_per_group      : int             – lines per panel (default 10)
    t                : float or None   – if given, shown in the title
    title            : str

    Returns
    -------
    matplotlib Figure
    """
    import matplotlib.cm as _cm
    import matplotlib.colors as _mcolors

    layer_names = list(layerwise_scores.keys())
    scores_mat  = np.stack(
        [np.asarray(layerwise_scores[ln], dtype=float) for ln in layer_names],
        axis=1
    )   # [N, L]
    N, L = scores_mat.shape
    mem = np.asarray(mem_scores, dtype=float)

    # ── x-axis labels ─────────────────────────────────────────────────────────
    x_labels = []
    for ln in layer_names:
        if ln == 'input':
            x_labels.append('Input')
        elif ln == 'output':
            x_labels.append('Output\n(logits)')
        else:
            depth = int(ln.split('_')[1]) + 1
            x_labels.append(f'Hidden {depth}')
    x = list(range(L))
    x_mid = L // 2   # annotation x-position

    # ── sample selection ───────────────────────────────────────────────────────
    order         = np.argsort(mem)
    if min_mem is not None:
        eligible      = order[mem[order] > min_mem][::-1]  # above threshold, desc
        most_mem_idx  = eligible[:n_per_group]
    else:
        most_mem_idx  = order[::-1][:n_per_group]
    least_mem_idx = order[:n_per_group]                    # lowest mem values

    # ── shared y-axis ──────────────────────────────────────────────────────────
    _global_min = float(scores_mat.min())
    _global_max = float(scores_mat.max())
    _y_lo = min(0.0, _global_min - 0.02)
    _y_hi = max(1.0, _global_max + 0.02)

    # ── colour helpers ─────────────────────────────────────────────────────────
    def _shades(cmap_name, n, vmin=0.40, vmax=0.88):
        cmap = _cm.get_cmap(cmap_name)
        return [cmap(v) for v in np.linspace(vmin, vmax, max(n, 1))]

    _BOX_STYLE = dict(boxstyle='round,pad=0.25', alpha=0.65, edgecolor='none')

    t_str = f'  ($t = {t}$)' if t is not None else ''

    with plt.rc_context(_PAPER_RC):
        fig, (ax_high, ax_low) = plt.subplots(
            1, 2, figsize=(max(8, 2.5 * L), 5.5),
            constrained_layout=True, sharey=True)

        _hi_label = (f'Most memorized  (mem > {min_mem}, top {len(most_mem_idx)}){t_str}'
                     if min_mem is not None else
                     f'Most memorized  (top {n_per_group}){t_str}')
        for ax, indices, cmap_name, panel_title in [
            (ax_high, most_mem_idx,  'Reds',  _hi_label),
            (ax_low,  least_mem_idx, 'Blues', f'Least memorized  (bottom {n_per_group}){t_str}'),
        ]:
            shades = _shades(cmap_name, len(indices))
            for shade, idx in zip(shades, indices):
                ax.plot(x, scores_mat[idx], color=shade, linewidth=1.6,
                        alpha=0.85)
                # annotation box at the midpoint layer
                y_ann = float(scores_mat[idx, x_mid])
                ax.text(x_mid, y_ann,
                        f'mem={mem[idx]:.2f}',
                        fontsize=6.5, ha='center', va='bottom',
                        color='black',
                        bbox={**_BOX_STYLE, 'facecolor': shade})

            ax.set_xticks(x)
            ax.set_xticklabels(x_labels)
            ax.set_xlabel('Layer')
            ax.set_ylabel('MP ratio')
            ax.set_ylim(_y_lo, _y_hi)
            ax.set_title(panel_title)

        fig.suptitle(title, fontsize=13)

    return fig


def plot_layerwise_mp_by_memorization_per_class(
        layerwise_scores, mem_scores, labels,
        n_per_group=10, t=None, min_mem=None, class_names=None,
        title_prefix='MP Ratio Across Layers — by Memorization'):
    """
    Per-class version of plot_layerwise_mp_by_memorization.

    For each class produces a two-panel figure (most / least memorized
    within that class).  Returns a dict keyed by integer class label.

    Parameters
    ----------
    layerwise_scores : OrderedDict {layer_name: array [N]}
    mem_scores       : array-like [N]
    labels           : array-like [N]  – integer class label per sample
    n_per_group      : int             – lines per panel (default 10)
    t                : float or None   – shown in panel titles if given
    class_names      : dict {int: str} or None
    title_prefix     : str             – prepended to "— Class <name>"

    Returns
    -------
    dict {class_label (int): matplotlib Figure}
    """
    import matplotlib.cm as _cm

    layer_names = list(layerwise_scores.keys())
    scores_mat  = np.stack(
        [np.asarray(layerwise_scores[ln], dtype=float) for ln in layer_names],
        axis=1
    )   # [N, L]
    N, L = scores_mat.shape
    mem    = np.asarray(mem_scores, dtype=float)
    labels = np.asarray(labels)

    x_labels = []
    for ln in layer_names:
        if ln == 'input':
            x_labels.append('Input')
        elif ln == 'output':
            x_labels.append('Output\n(logits)')
        else:
            depth = int(ln.split('_')[1]) + 1
            x_labels.append(f'Hidden {depth}')
    x     = list(range(L))
    x_mid = L // 2

    _global_min = float(scores_mat.min())
    _global_max = float(scores_mat.max())
    _y_lo = min(0.0, _global_min - 0.02)
    _y_hi = max(1.0, _global_max + 0.02)

    def _shades(cmap_name, n, vmin=0.40, vmax=0.88):
        cmap = _cm.get_cmap(cmap_name)
        return [cmap(v) for v in np.linspace(vmin, vmax, max(n, 1))]

    _BOX_STYLE = dict(boxstyle='round,pad=0.25', alpha=0.65, edgecolor='none')
    t_str = f'  ($t = {t}$)' if t is not None else ''

    figs = {}
    for cls in sorted(np.unique(labels).tolist()):
        cls_idx  = np.where(labels == cls)[0]
        cls_mem  = mem[cls_idx]
        cls_mat  = scores_mat[cls_idx]          # [Nc, L]

        order = np.argsort(cls_mem)
        if min_mem is not None:
            eligible     = order[cls_mem[order] > min_mem][::-1]
            n_take       = min(n_per_group, len(eligible))
            most_mem_idx = eligible[:n_take]
        else:
            n_take       = min(n_per_group, len(order) // 2)
            most_mem_idx = order[::-1][:n_take]
        least_mem_idx = order[:min(n_per_group, len(order) // 2)]

        cls_label = (class_names or {}).get(cls, str(cls))
        suptitle  = f'{title_prefix} — Class {cls_label}'

        with plt.rc_context(_PAPER_RC):
            fig, (ax_high, ax_low) = plt.subplots(
                1, 2, figsize=(max(8, 2.5 * L), 5.5),
                constrained_layout=True, sharey=True)

            for ax, indices, cmap_name, panel_title in [
                (ax_high, most_mem_idx,  'Reds',
                 f'Most memorized  (top {n_take}){t_str}'),
                (ax_low,  least_mem_idx, 'Blues',
                 f'Least memorized  (bottom {n_take}){t_str}'),
            ]:
                shades = _shades(cmap_name, len(indices))
                for shade, idx in zip(shades, indices):
                    ax.plot(x, cls_mat[idx], color=shade, linewidth=1.6,
                            alpha=0.85)
                    y_ann = float(cls_mat[idx, x_mid])
                    ax.text(x_mid, y_ann,
                            f'mem={cls_mem[idx]:.2f}',
                            fontsize=6.5, ha='center', va='bottom',
                            color='black',
                            bbox={**_BOX_STYLE, 'facecolor': shade})

                ax.set_xticks(x)
                ax.set_xticklabels(x_labels)
                ax.set_xlabel('Layer')
                ax.set_ylabel('MP ratio')
                ax.set_ylim(_y_lo, _y_hi)
                ax.set_title(panel_title)

            fig.suptitle(suptitle, fontsize=13)

        figs[cls] = fig

    return figs



def plot_memorization_vs_mp_layerwise(layerwise_scores, mem_scores, labels=None,
                                      t=None, class_names=None,
                                      title='Memorization vs MP Ratio — by Layer'):
    """
    Scatter plot of memorization score vs MP ratio, one subplot per layer.

    Each point is one training sample.  If labels are provided, points are
    coloured by class.  A linear trend line is overlaid on each panel.

    Parameters
    ----------
    layerwise_scores : OrderedDict {layer_name: array [N]}
    mem_scores       : array-like [N]
    labels           : array-like [N] or None  – integer class labels for colouring
    t                : float or None           – shown in the title if given
    class_names      : dict {int: str} or None
    title            : str

    Returns
    -------
    matplotlib Figure
    """
    import matplotlib.cm as _cm

    layer_names = list(layerwise_scores.keys())
    scores_mat  = np.stack(
        [np.asarray(layerwise_scores[ln], dtype=float) for ln in layer_names],
        axis=1
    )   # [N, L]
    N, L = scores_mat.shape
    mem = np.asarray(mem_scores, dtype=float)

    x_labels = []
    for ln in layer_names:
        if ln == 'input':
            x_labels.append('Input')
        elif ln == 'output':
            x_labels.append('Output\n(logits)')
        else:
            depth = int(ln.split('_')[1]) + 1
            x_labels.append(f'Hidden {depth}')

    t_str = f'  ($t = {t}$)' if t is not None else ''

    # ── colours ────────────────────────────────────────────────────────────────
    if labels is not None:
        labels_arr = np.asarray(labels)
        classes    = sorted(np.unique(labels_arr).tolist())
        cmap       = _cm.get_cmap('tab10', len(classes))
        colour_map = {c: cmap(i) for i, c in enumerate(classes)}
        point_colours = [colour_map[int(l)] for l in labels_arr]
    else:
        point_colours = ['steelblue'] * N

    with plt.rc_context(_PAPER_RC):
        ncols = min(L, 4)
        nrows = (L + ncols - 1) // ncols
        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(4.5 * ncols, 4.0 * nrows),
            constrained_layout=True)
        axes = np.array(axes).flatten()

        for i, (ln, xlabel) in enumerate(zip(layer_names, x_labels)):
            ax  = axes[i]
            mp  = scores_mat[:, i]

            ax.scatter(mem, mp, c=point_colours, s=12, alpha=0.55,
                       linewidths=0)

            # trend line
            if len(mem) > 1:
                z = np.polyfit(mem, mp, 1)
                p = np.poly1d(z)
                x_line = np.linspace(mem.min(), mem.max(), 200)
                ax.plot(x_line, p(x_line), color='black',
                        linewidth=1.4, linestyle='--', alpha=0.7)

            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.set_xlabel('Memorization score')
            ax.set_ylabel('MP ratio')
            ax.set_title(f'{xlabel}{t_str}')

        # hide unused axes
        for j in range(L, len(axes)):
            axes[j].set_visible(False)

        # class legend
        if labels is not None:
            handles = [
                plt.Line2D([0], [0], marker='o', color='w',
                           markerfacecolor=colour_map[c], markersize=7,
                           label=(class_names or {}).get(c, str(c)))
                for c in classes
            ]
            fig.legend(handles=handles, title='Class',
                       loc='lower right', fontsize=8)

        fig.suptitle(title, fontsize=13)

    return fig


def plot_memorization_mp_correlation_layerwise(
        layerwise_per_t, mem_scores,
        descending_mem=True, descending_mp=False,
        title='Memorization vs MP Ratio Overlap — by Layer'):
    """
    Overlap plot of memorization ranking vs MP ratio ranking at each layer,
    for multiple t values.  One subplot per layer; one coloured line per t.

    For each percentile threshold p (1%..100%), computes what fraction of the
    top-p% most-memorized samples also appear in the top-p% lowest-MP samples
    at that layer.  The diagonal (dashed) shows random-chance overlap.

    Parameters
    ----------
    layerwise_per_t : dict {t_val: OrderedDict {layer_name: array [N]}}
    mem_scores      : array-like [N]
    descending_mem  : bool  – True  → highest memorization ranked first
    descending_mp   : bool  – False → lowest MP (boundary) ranked first
    title           : str

    Returns
    -------
    matplotlib Figure
    """
    import matplotlib.cm as _cm
    from risk_comparison import compare_by_top_percentages

    mem        = np.asarray(mem_scores, dtype=float)
    t_vals     = sorted(layerwise_per_t.keys())
    layer_names = list(next(iter(layerwise_per_t.values())).keys())
    L           = len(layer_names)

    x_labels = []
    for ln in layer_names:
        if ln == 'input':
            x_labels.append('Input')
        elif ln == 'output':
            x_labels.append('Output (logits)')
        else:
            depth = int(ln.split('_')[1]) + 1
            x_labels.append(f'Hidden {depth}')

    layer_colors = _cm.plasma(np.linspace(0.1, 0.9, L))
    pcts  = [i / 100 for i in range(1, 101)]
    x_pct = [p * 100 for p in pcts]

    figs = {}
    for t_val in t_vals:
        with plt.rc_context(_PAPER_RC):
            fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)

            # diagonal = random chance
            ax.plot(x_pct, x_pct, color='gray', lw=0.9,
                    linestyle='--', alpha=0.55, label='_nolegend_')

            for ln, xlabel, color in zip(layer_names, x_labels, layer_colors):
                mp  = np.asarray(layerwise_per_t[t_val][ln], dtype=float)
                cmp = compare_by_top_percentages(
                    mem, mp,
                    descending_a=descending_mem,
                    descending_mp=descending_mp)
                ys  = [cmp[p] * 100 for p in pcts]
                ax.plot(x_pct, ys, color=color, lw=1.6, label=xlabel)

            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            ax.set_xlabel('Top-p%  (memorization)')
            ax.set_ylabel('Overlap %')
            ax.set_title(f'{title}  (t = {t_val})')
            ax.legend(title='Layer', fontsize=9)
            ax.grid(True, alpha=0.2)

        figs[t_val] = fig

    return figs


# ── MIA diagnostic plots ──────────────────────────────────────────────────────

def plot_compare_stability(scores_mp, scores_mean, scores_std,
                           descending_mp=False,
                           descending_mean=True, descending_std=False,
                           title='MP Ratio vs Ensemble Stability'):
    """
    Two-panel overlap figure comparing MP ratio rankings against ensemble
    logit mean and std.

    Left panel  – MP ratio ∩ ensemble mean logit overlap
        High overlap: samples with low/high MP ratio also have consistently
        high/low mean logit across ensemble runs.
    Right panel – MP ratio ∩ ensemble std logit overlap
        High overlap: samples with low/high MP ratio also have
        high/low prediction instability across ensemble runs.

    Parameters
    ----------
    scores_mp    : array-like [N]  – MP ratio score per training sample
    scores_mean  : array-like [N]  – per-sample ensemble logit mean
                                     (predicted-class logit mean across K models)
    scores_std   : array-like [N]  – per-sample ensemble logit std
                                     (predicted-class logit std across K models)
    descending_mp   : bool – sort MP scores descending before ranking
    descending_mean : bool – sort mean scores descending before ranking
    descending_std  : bool – sort std scores descending before ranking
    title           : str

    Returns
    -------
    matplotlib Figure
    """
    from risk_comparison import compare_by_top_percentages

    percentages = list(range(1, 101))

    def _overlaps(scores_a, scores_b, desc_a, desc_b):
        res = compare_by_top_percentages(scores_a, scores_b,
                                         descending_a=desc_a,
                                         descending_mp=desc_b)
        return [res[p / 100] * 100 for p in percentages]

    ov_mean = _overlaps(scores_mp, scores_mean, descending_mp, descending_mean)
    ov_std  = _overlaps(scores_mp, scores_std,  descending_mp, descending_std)

    mp_dir   = '↓' if descending_mp   else '↑'
    mean_dir = '↓' if descending_mean else '↑'
    std_dir  = '↓' if descending_std  else '↑'

    _MEAN_CLR = '#238B45'   # green – mean
    _STD_CLR  = '#CB181D'   # red   – std
    _BASE_CLR = '#888888'

    with plt.rc_context(_PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)

        for ax, ov_stab, stab_clr, stab_lbl, panel_title, dir_note in [
            (axes[0], ov_mean, _MEAN_CLR,
             'MP ratio $\\cap$ mean logit', 'MP Ratio vs ensemble mean logit',
             f'(MP: {mp_dir}, Mean: {mean_dir})'),
            (axes[1], ov_std,  _STD_CLR,
             'MP ratio $\\cap$ logit std', 'MP Ratio vs ensemble logit std',
             f'(MP: {mp_dir}, Std: {std_dir})'),
        ]:
            ax.plot(percentages, ov_stab, color=stab_clr,  linewidth=2.2,
                    label=stab_lbl)
            ax.plot([0, 100], [0, 100],   color=_BASE_CLR, linewidth=1.2,
                    linestyle='--', label='Random baseline')
            ax.set_xlabel('Top-$p$\\% threshold')
            ax.set_ylabel('Overlap (\\%)')
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            ax.set_title(f'{panel_title}  {dir_note}')
            ax.legend(loc='lower right')

        fig.suptitle(title, fontsize=13)

    return fig


def plot_confidence(conf_results, title='Softmax Logit Scores'):
    """
    Two-panel figure showing confidence score distributions for training points.

    Panel 1: histogram of 'correct' (true-label softmax confidence)
    Panel 2: histogram of 'max'     (max-class softmax confidence)

    Parameters
    ----------
    conf_results : dict
        Output of confidence.model_confidence — keys 'correct' and 'max',
        each an np.ndarray [N].
    title : str

    Returns
    -------
    matplotlib Figure
    """
    _CLR = '#2171B5'   # blue

    with plt.rc_context(_PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        bins = np.linspace(0, 1, 40)

        panels = [
            ('correct', 'True-label softmax confidence',  axes[0]),
            ('max',     'Max softmax confidence',          axes[1]),
        ]
        for key, xlabel, ax in panels:
            ax.hist(conf_results[key], bins=bins, color=_CLR, alpha=0.75, linewidth=0)
            ax.set_xlabel(xlabel)
            ax.set_ylabel('Count')
            ax.set_title(key)

        fig.suptitle(title, fontsize=13)

    return fig


# ── Data Maps plot ─────────────────────────────────────────────────────────────

def plot_data_maps(data_maps, mp_scores=None, title='Data Maps'):
    """
    Scatter plot of training-point dynamics from compute_data_maps.

    x-axis : confidence   (mean P(true label) across epochs)
    y-axis : variability  (std  P(true label) across epochs)

    If mp_scores is None  → single panel coloured by correctness.
    If mp_scores provided → two panels:
        Left  : coloured by correctness (fraction epochs correct)
        Right : coloured by MP ratio (RdYlGn; red = boundary risk, green = typical)

    Parameters
    ----------
    data_maps : dict with keys 'confidence', 'variability', 'correctness'
        Output of confidence.compute_data_maps.
    mp_scores : array-like [N] or None – MP ratio scores for the right panel.
    title : str

    Returns
    -------
    matplotlib Figure
    """
    conf = np.asarray(data_maps['confidence'])
    var  = np.asarray(data_maps['variability'])
    corr = np.asarray(data_maps['correctness'])

    def _annotate(ax):
        ax.text(0.02, 0.97, 'hard-to-learn', transform=ax.transAxes,
                fontsize=9, va='top', color='#CB181D')
        ax.text(0.98, 0.97, 'ambiguous', transform=ax.transAxes,
                fontsize=9, va='top', ha='right', color='#888888')
        ax.text(0.02, 0.03, 'easy-to-learn', transform=ax.transAxes,
                fontsize=9, va='bottom', color='#2171B5')
        ax.set_xlabel('Confidence  (mean $P$(true label))')
        ax.set_ylabel('Variability  (std $P$(true label))')

    n_panels = 2 if mp_scores is not None else 1

    with plt.rc_context(_PAPER_RC):
        fig, axes = plt.subplots(1, n_panels,
                                 figsize=(7.5 * n_panels, 5.5),
                                 constrained_layout=True)
        if n_panels == 1:
            axes = [axes]

        # ── left / only panel : coloured by correctness ───────────────────
        sc0 = axes[0].scatter(conf, var, c=corr, cmap='RdYlGn',
                              vmin=0, vmax=1, alpha=0.6, s=12, linewidths=0)
        plt.colorbar(sc0, ax=axes[0], label='Correctness')
        axes[0].set_title('Coloured by correctness')
        _annotate(axes[0])

        # ── right panel : coloured by MP ratio ────────────────────────────
        if mp_scores is not None:
            mp = np.asarray(mp_scores, dtype=float)
            if len(mp) != len(conf):
                axes[1].text(0.5, 0.5,
                             f'mp_scores length mismatch\n({len(mp)} vs {len(conf)})\nRestart kernel & re-run.',
                             ha='center', va='center', transform=axes[1].transAxes,
                             fontsize=10, color='red')
                axes[1].set_title('Coloured by MP ratio (skipped)')
            else:
                sc1 = axes[1].scatter(conf, var, c=mp, cmap='RdYlGn',
                                      alpha=0.6, s=12, linewidths=0)
                plt.colorbar(sc1, ax=axes[1], label='MP ratio')
                axes[1].set_title('Coloured by MP ratio')
                _annotate(axes[1])

        fig.suptitle(title, fontsize=13)

    return fig


# ── Memorization value plot ────────────────────────────────────────────────────

def plot_memorization(mem_scores, mp_scores=None,
                      title='Memorization Values (Feldman 2020)'):
    """
    One- or two-panel figure for Feldman memorization values.

    If mp_scores is None : single histogram of memorization values.
    If mp_scores provided : left histogram + right scatter (mem vs MP ratio).

    Parameters
    ----------
    mem_scores : array-like [N]         – output of memorization.compute_memorization
    mp_scores  : array-like [N] or None – MP ratio scores for the scatter panel
    title      : str

    Returns
    -------
    matplotlib Figure
    """
    mem   = np.asarray(mem_scores)
    ncols = 2 if mp_scores is not None else 1

    with plt.rc_context(_PAPER_RC):
        fig, axes = plt.subplots(1, ncols,
                                  figsize=(6.5 * ncols, 4.5),
                                  constrained_layout=True)
        if ncols == 1:
            axes = [axes]

        # ── histogram ─────────────────────────────────────────────────────
        axes[0].hist(mem, bins=40, color='#6A51A3', alpha=0.8, linewidth=0)
        axes[0].axvline(0, color='#888888', linestyle='--', linewidth=1.2)
        axes[0].set_xlabel('Memorization value')
        axes[0].set_ylabel('Count')
        axes[0].set_title('Distribution of memorization values')

        # ── scatter vs MP ratio ────────────────────────────────────────────
        if mp_scores is not None:
            mp = np.asarray(mp_scores)
            if len(mp) != len(mem):
                axes[1].text(0.5, 0.5,
                             f'mp_scores length mismatch\n({len(mp)} vs {len(mem)})\nRestart kernel & re-run.',
                             ha='center', va='center', transform=axes[1].transAxes,
                             fontsize=10, color='red')
                axes[1].set_title('Memorization vs MP ratio (skipped)')
                fig.suptitle(title, fontsize=13)
                return fig
            axes[1].scatter(mp, mem, alpha=0.4, s=10, linewidths=0, color='#6A51A3')
            axes[1].axhline(0, color='#888888', linestyle='--', linewidth=1.0)
            # fitted regression line
            _valid = np.isfinite(mp) & np.isfinite(mem)
            if _valid.sum() >= 2:
                _z = np.polyfit(mp[_valid], mem[_valid], 1)
                _x_fit = np.linspace(mp[_valid].min(), mp[_valid].max(), 200)
                axes[1].plot(_x_fit, np.polyval(_z, _x_fit),
                             color='#CB181D', linewidth=2.0, alpha=0.8)
            axes[1].set_xlabel('MP ratio score')
            axes[1].set_ylabel('Memorization value')
            axes[1].set_title('Memorization vs MP ratio')

        fig.suptitle(title, fontsize=13)

    return fig

