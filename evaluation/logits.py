"""
logits.py
=========
Single-model softmax confidence and K-model ensemble logit stability analysis.

Single-model
------------
model_confidence  – softmax probability scores for one model.
                    Returns {'correct': ndarray [N], 'max': ndarray [N]}.

Ensemble stability (K models)
------------------------------
train_ensemble          – train K independent models, return list of trained models
ensemble_logits         – collect raw logits [K, N, C] for a dataset
logit_stats             – compute per-sample mean and variance across the ensemble

Dataset-specific wrappers
--------------------------
train_toy_ensemble      – Gaussian toy  : MLPToyClassifier(d, k)
train_cifar10_ensemble  – CIFAR-10      : MLPCifar10Classifier(d=3072, k)
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
import torch.nn.functional as F

from train import train, _to_tensor
from prepare_datsets import DEVICE
from architectures import MLPToyClassifier, MLPCifar10Classifier


# ── single-model confidence ───────────────────────────────────────────────────

def model_confidence(model, X, y, device=None):
    """
    Softmax confidence scores for one model on one set of points.

    No member/non-member split, no ROC, no AUC — just per-sample confidence.

    Parameters
    ----------
    model  : nn.Module – trained classifier (raw logits out)
    X      : array-like or Tensor [N, D]
    y      : array-like or Tensor [N], long – true class labels
    device : torch.device or str or None (defaults to DEVICE)

    Returns
    -------
    dict with two np.ndarray keys:
        'correct' : softmax prob at the true label index  [N]
        'max'     : max softmax prob over all classes     [N]
    """
    if device is None:
        device = DEVICE

    model.eval()
    X_t = _to_tensor(X, torch.float32, device)
    y_t = _to_tensor(y, torch.long,    device)

    with torch.no_grad():
        probs = F.softmax(model(X_t), dim=1)         # [N, k]

    correct = probs[torch.arange(len(y_t)), y_t]     # [N]
    maximum = probs.max(dim=1).values                 # [N]

    return {
        'correct': correct.cpu().numpy(),
        'max':     maximum.cpu().numpy(),
    }


# ── generic ensemble training ──────────────────────────────────────────────────

def train_ensemble(model_cls, model_kwargs, X_train, y_train,
                   K=5, epochs=200, lr=1e-3, device=None):
    """
    Train K independent models with different random initialisations.

    Each model is a fresh instance of model_cls(**model_kwargs), so weights
    are randomly re-initialised for every run. Training hyperparameters
    (epochs, lr) are identical across all runs.

    Parameters
    ----------
    model_cls    : class  – model constructor
    model_kwargs : dict   – constructor arguments, e.g. {'d': 2, 'k': 3}
    X_train      : torch.Tensor [N, D]
    y_train      : torch.Tensor [N], long
    K            : int   – number of ensemble members
    epochs       : int
    lr           : float – Adam learning rate
    device       : torch.device or None (defaults to DEVICE)

    Returns
    -------
    models : list[nn.Module]  – K trained models in eval() mode
    """
    if device is None:
        device = DEVICE

    models = []
    for i in range(K):
        model = model_cls(**model_kwargs)
        model = train(model, X_train, y_train, epochs=epochs, lr=lr, device=device)
        model.eval()
        models.append(model)
        print(f'  [{i + 1}/{K}] model trained')

    return models


# ── dataset-specific wrappers ──────────────────────────────────────────────────

def train_toy_ensemble(X_train, y_train, K=5, epochs=200, lr=1e-3, device=None):
    """
    Train K MLPToyClassifier models on Gaussian toy data.

    d and k are inferred from X_train and y_train, matching the architecture
    used in toy_potential_experiment.ipynb.

    Parameters
    ----------
    X_train : torch.Tensor [N, D]
    y_train : torch.Tensor [N], long
    K       : int
    epochs  : int
    lr      : float
    device  : torch.device or None

    Returns
    -------
    models : list[MLPToyClassifier]  – K trained models
    """
    d = X_train.shape[1]
    k = int(y_train.max().item()) + 1
    return train_ensemble(MLPToyClassifier, {'d': d, 'k': k},
                          X_train, y_train, K=K, epochs=epochs, lr=lr, device=device)


def train_cifar10_ensemble(X_train, y_train, K=5, epochs=200, lr=1e-3, device=None):
    """
    Train K MLPCifar10Classifier models on CIFAR-10 data.

    Architecture: 3072 → 1024 → 512 → 256 → k, matching cifar10_potential_experiment.ipynb.

    Parameters
    ----------
    X_train : torch.Tensor [N, 3072]
    y_train : torch.Tensor [N], long
    K       : int
    epochs  : int
    lr      : float
    device  : torch.device or None

    Returns
    -------
    models : list[MLPCifar10Classifier]  – K trained models
    """
    k = int(y_train.max().item()) + 1
    return train_ensemble(MLPCifar10Classifier, {'d': 3072, 'k': k},
                          X_train, y_train, K=K, epochs=epochs, lr=lr, device=device)


# ── logit collection ───────────────────────────────────────────────────────────

def ensemble_logits(models, X, device=None):
    """
    Collect raw logits from every ensemble member for all N samples.

    Parameters
    ----------
    models : list[nn.Module]  – K trained models
    X      : torch.Tensor [N, D]
    device : torch.device or None

    Returns
    -------
    logits : torch.Tensor [K, N, C]  – raw logits (before softmax)
             K = ensemble size, N = number of samples, C = number of classes
    """
    if device is None:
        device = DEVICE

    X_t = _to_tensor(X, torch.float32, device)

    all_logits = []
    with torch.no_grad():
        for model in models:
            model.eval()
            all_logits.append(model(X_t))   # [N, C]

    return torch.stack(all_logits)          # [K, N, C]


# ── statistics ─────────────────────────────────────────────────────────────────

def logit_stats(logits):
    """
    Compute per-sample mean and variance of logits across the ensemble.

    Parameters
    ----------
    logits : torch.Tensor [K, N, C]  – output of ensemble_logits

    Returns
    -------
    mean : torch.Tensor [N, C]  – mean logit per sample per class
    var  : torch.Tensor [N, C]  – variance of logits per sample per class
    """
    mean = logits.mean(dim=0)              # [N, C]
    var  = logits.var(dim=0, unbiased=True)  # [N, C]
    return mean, var
