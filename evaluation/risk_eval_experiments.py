"""
risk_eval_experiments.py
========================
Experiment runners — build MagnitudePotential and render risk heatmaps.

run_experiment           – generic: accepts any (X, labels) pair
run_toy_experiment       – Gaussian wrapper
run_cifar10_experiment   – CIFAR-10 wrapper
"""

import torch

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from magnitude_potential import MagnitudePotential
from evaluation.plot_evals import plot_risk_heatmaps
from prepare_datsets import make_gaussians, load_cifar10, _CIFAR10_NAMES, DEVICE
from paths import MAGNITUDE_POTENTIAL_FIG_DIR


# ── generic runner ─────────────────────────────────────────────────────────────

def run_experiment(X, labels, t=1.0, resolution=40, device=None,
                   save_dir=None, tag='exp', class_names=None, mode='global_ratio', dataset='unknown'):
    """
    Build MagnitudePotential on (X, labels) and render risk heatmaps.

    Parameters
    ----------
    X           : torch.Tensor [N, D]
    labels      : torch.Tensor [N], long
    t           : float  – magnitude scale parameter
    resolution  : int    – heatmap grid side length
    device      : torch.device or None
    save_dir    : str or None – save figures as PNG files here
    tag         : str    – filename prefix when save_dir is given
    class_names : dict {label_int: str} or None
    mode        : str – 'global_ratio', 'outclass_ratio', or 'additive_ratio'

    Returns
    -------
    mp   : MagnitudePotential
    figs : dict with key 'risk'
    """
    if device is None:
        device = DEVICE

    X      = X.to(device)
    labels = labels.to(device)

    mp = MagnitudePotential(X, device=device, classes=labels)

    figs = {}

    figs['risk'] = plot_risk_heatmaps(
        mp, X, labels, t=t, resolution=resolution,
        device=device, class_names=class_names, mode=mode)


    if save_dir is not None:
        import pathlib
        base = MAGNITUDE_POTENTIAL_FIG_DIR if save_dir is True else pathlib.Path(save_dir)
        save_path = base / dataset / mode
        save_path.mkdir(parents=True, exist_ok=True)
        for name, fig in figs.items():
            fig.savefig(save_path / f'{name}_{tag}_t{t}.png', bbox_inches='tight', dpi=120)
        print(f'Figures saved to {save_path}')

    return mp, figs


# ── dataset-specific wrappers ─────────────────────────────────────────────────

def run_toy_experiment(k=3, d=2, n_per_class=150, t=1.0, resolution=40,
                       device=None, seed=0, save_dir=None, mode='global_ratio'):
    """Gaussian toy experiment. Thin wrapper around run_experiment."""
    X, labels, _ = make_gaussians(k, d, n_per_class=n_per_class, seed=seed)
    tag = f'gaussian_k{k}_d{d}'
    return run_experiment(X, labels, t=t, resolution=resolution, device=device,
                          save_dir=save_dir, tag=tag, mode=mode, dataset='gaussian')


def run_cifar10_experiment(classes=None, n_per_class=200, t=1.0, resolution=40,
                           device=None, seed=0, save_dir=None, mode='global_ratio'):
    """CIFAR-10 experiment. Thin wrapper around run_experiment."""
    X, labels = load_cifar10(classes=classes, n_per_class=n_per_class, seed=seed)
    tag = 'cifar10'
    return run_experiment(X, labels, t=t, resolution=resolution, device=device,
                          save_dir=save_dir, tag=tag,
                          class_names=_CIFAR10_NAMES, mode=mode,
                          dataset='cifar10')
