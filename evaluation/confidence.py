"""
confidence.py
=============
Data Maps–based training-dynamics confidence (Swayamdipta et al., 2020).

Trains a model from scratch while recording the per-epoch softmax probability
of the true label for each training point.  Returns three per-sample statistics:

    confidence   – mean  P(true label) across epochs
    variability  – std   P(true label) across epochs
    correctness  – fraction of epochs where argmax prediction == true label

These statistics characterise how a model "sees" each training point over the
course of optimisation:
  * easy-to-learn   : high confidence, low variability, high correctness
  * ambiguous       : moderate confidence, high variability
  * hard-to-learn   : low confidence across all epochs

Public API
----------
compute_data_maps  – train a model, record epoch dynamics, return dict of statistics
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train import _to_tensor
from prepare_datsets import DEVICE


# ── Data Maps ─────────────────────────────────────────────────────────────────

def compute_data_maps(model_cls, model_kwargs, X_train, y_train,
                      epochs=200, lr=1e-3, record_every=1, device=None):
    """
    Train a model from scratch and record Data Maps statistics
    (Swayamdipta et al., 2020).

    At every `record_every` epoch, for each training point, records:
      - softmax probability of the true label
      - whether the argmax prediction was correct

    Parameters
    ----------
    model_cls    : class  – model constructor
    model_kwargs : dict   – e.g. {'d': 784, 'k': 10}
    X_train      : Tensor or array [N, D]
    y_train      : Tensor or array [N], long
    epochs       : int   – total training epochs
    lr           : float – Adam learning rate
    record_every : int   – record stats every this many epochs (default: every epoch)
    device       : torch.device or None

    Returns
    -------
    dict with:
        'confidence'  : np.ndarray [N]  – mean P(true label) across snapshots
        'variability' : np.ndarray [N]  – std  P(true label) across snapshots
        'correctness' : np.ndarray [N]  – fraction of snapshots with correct prediction
    """
    if device is None:
        device = DEVICE

    model   = model_cls(**model_kwargs).to(device)
    opt     = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    X_t = _to_tensor(X_train, torch.float32, device)
    y_t = _to_tensor(y_train, torch.long,    device)
    N   = len(y_t)

    probs_history   = []   # list of ndarray [N]
    correct_history = []   # list of ndarray [N] bool

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(X_t), y_t)
        loss.backward()
        opt.step()

        if epoch % record_every == 0:
            model.eval()
            with torch.no_grad():
                probs  = F.softmax(model(X_t), dim=1)               # [N, k]
                p_true = probs[torch.arange(N), y_t].cpu().numpy()  # [N]
                corr   = (probs.argmax(dim=1) == y_t).cpu().numpy() # [N] bool
            probs_history.append(p_true)
            correct_history.append(corr)

    probs_arr   = np.stack(probs_history,   axis=0)  # [snapshots, N]
    correct_arr = np.stack(correct_history, axis=0)  # [snapshots, N]

    return {
        'confidence':  probs_arr.mean(axis=0).astype(np.float32),
        'variability': probs_arr.std(axis=0).astype(np.float32),
        'correctness': correct_arr.mean(axis=0).astype(np.float32),
    }
