"""
train.py
========
Generic training, evaluation, and model persistence for any nn.Module classifier.
Works with MLPToyClassifier, MLPCifar10Classifier, TransformerModArith, etc.
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn

from paths import MAGNITUDE_POTENTIAL_MODELS_DIR
from prepare_datsets import DEVICE


def _to_tensor(x, dtype, device):
    """Accept a tensor or numpy array; return a tensor on device."""
    if isinstance(x, torch.Tensor):
        return x.to(dtype=dtype, device=device)
    return torch.tensor(x, dtype=dtype, device=device)


# ── training ──────────────────────────────────────────────────────────────────

def train(model, X_train, y_train, epochs=200, lr=1e-3, device=None):
    """Train MLPToyClassifier in place and return it."""
    if device is None:
        device = DEVICE
    model.to(device)
    opt     = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    X_t = _to_tensor(X_train, torch.float32, device)
    y_t = _to_tensor(y_train, torch.long,    device)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(X_t), y_t)
        loss.backward()
        opt.step()
    return model


# ── evaluation ────────────────────────────────────────────────────────────────

def evaluate(model, X_test, y_test, device=None):
    """Return classification accuracy on (X_test, y_test)."""
    if device is None:
        device = DEVICE
    model.eval()
    X_t = _to_tensor(X_test, torch.float32, device)
    y_t = _to_tensor(y_test, torch.long,    device)
    with torch.no_grad():
        preds = model(X_t).argmax(dim=1)
    return float((preds == y_t).float().mean().item())


# ── persistence ───────────────────────────────────────────────────────────────

def save_model(model, name='gaussian_classifier'):
    """Save model state dict to MAGNITUDE_POTENTIAL_MODELS_DIR/<name>.pt."""
    MAGNITUDE_POTENTIAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MAGNITUDE_POTENTIAL_MODELS_DIR / f'{name}.pt'
    torch.save(model.state_dict(), path)
    print(f'Model saved to {path}')
    return path


def train_with_snapshots(model, X_train, y_train,
                         X_val=None, y_val=None,
                         X_test=None, y_test=None,
                         epochs=300, lr=1e-3, weight_decay=0.0,
                         device=None, snapshot_every=10,
                         epoch_offset=0, optimizer='adamw',
                         loss='cross_entropy'):
    """
    Train model and save logit-layer snapshots every `snapshot_every` epochs.

    Logits are the raw pre-softmax outputs of the model's final linear layer.
    Train, validation, and test sets are all evaluated at each snapshot,
    together with parameter weight norms.

    Parameters
    ----------
    model          : nn.Module  – model to train (modified in place)
    X_train        : array [N_train, D]
    y_train        : array [N_train]
    X_val          : array [N_val, D]  or None  – validation set (monitored, not trained on)
    y_val          : array [N_val]     or None
    X_test         : array [N_test, D] or None  – held-out test set
    y_test         : array [N_test]    or None
    epochs         : int   – number of training epochs to run from this call
    lr             : float – learning rate
    weight_decay   : float – L2 regularisation; 0.0 = no regularisation
    device         : torch.device or None
    snapshot_every : int   – save a snapshot every this many epochs (also epoch 0 and final)
    epoch_offset   : int   – added to every reported epoch number; use when resuming
                             training so snapshots are labelled with absolute epoch
    optimizer      : str   – 'adamw' (default), 'adam', or 'sgd'
                             'sgd' = full-batch gradient descent, no momentum (as in
                             arXiv:2511.01938); weight_decay applied as L2 penalty
    loss           : str   – 'cross_entropy' (default) or 'mse'
                             'mse' uses MSELoss with one-hot targets (as in
                             arXiv:2511.01938 similarity/train.py); y_train must be
                             class indices (LongTensor), conversion is done internally

    Returns
    -------
    model     : trained model in eval() mode
    snapshots : list[dict], one entry per snapshot:
        'epoch'            : int
        'model_state_dict' : OrderedDict (on CPU)
        'train_logits'     : ndarray [N_train, K]
        'val_logits'       : ndarray [N_val,   K] or None
        'test_logits'      : ndarray [N_test,  K] or None
        'train_loss'       : float
        'val_loss'         : float or None
        'test_loss'        : float or None
        'train_acc'        : float
        'val_acc'          : float or None
        'test_acc'         : float or None
        'weight_norm'      : float  – L2 norm of all parameters
    """
    if device is None:
        device = DEVICE
    model.to(device)
    _opt = optimizer.lower()
    if _opt == 'sgd':
        opt = torch.optim.SGD(model.parameters(), lr=lr,
                              weight_decay=weight_decay, momentum=0.0)
    elif _opt == 'adam':
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:  # adamw (default)
        opt = (torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
               if weight_decay > 0
               else torch.optim.Adam(model.parameters(), lr=lr))
    import torch.nn.functional as _F
    if loss.lower() == 'mse':
        def loss_fn(logits, y_idx):
            y_oh = _F.one_hot(y_idx, logits.shape[1]).float()
            return _F.mse_loss(logits, y_oh)
    else:
        loss_fn = nn.CrossEntropyLoss()

    X_tr = _to_tensor(X_train, torch.float32, device)
    y_tr = _to_tensor(y_train, torch.long,    device)
    X_va = _to_tensor(X_val,   torch.float32, device) if X_val  is not None else None
    y_va = _to_tensor(y_val,   torch.long,    device) if y_val  is not None else None
    X_te = _to_tensor(X_test,  torch.float32, device) if X_test is not None else None
    y_te = _to_tensor(y_test,  torch.long,    device) if y_test is not None else None

    snapshots = []

    def _weight_norm():
        return float(sum(p.data.norm(2).item() ** 2 for p in model.parameters()) ** 0.5)

    def _eval_split(X, y):
        if X is None:
            return None, None
        logits = model(X).cpu().numpy()
        loss   = float(loss_fn(model(X), y).item())
        acc    = float((logits.argmax(1) == y.cpu().numpy()).mean())
        return logits, loss, acc

    def _take_snapshot(epoch, train_loss_val):
        model.eval()
        with torch.no_grad():
            train_logits = model(X_tr).cpu().numpy()
            train_acc    = float((train_logits.argmax(1) == y_tr.cpu().numpy()).mean())

            val_logits, val_loss, val_acc = (None, None, None)
            if X_va is not None:
                val_logits = model(X_va).cpu().numpy()
                val_loss   = float(loss_fn(model(X_va), y_va).item())
                val_acc    = float((val_logits.argmax(1) == y_va.cpu().numpy()).mean())

            test_logits, test_loss, test_acc = (None, None, None)
            if X_te is not None:
                test_logits = model(X_te).cpu().numpy()
                test_loss   = float(loss_fn(model(X_te), y_te).item())
                test_acc    = float((test_logits.argmax(1) == y_te.cpu().numpy()).mean())

        snapshots.append({
            'epoch':            epoch,
            'model_state_dict': {k: v.cpu().clone() for k, v in model.state_dict().items()},
            'train_logits':     train_logits,
            'val_logits':       val_logits,
            'test_logits':      test_logits,
            'train_loss':       float(train_loss_val),
            'val_loss':         val_loss,
            'test_loss':        test_loss,
            'train_acc':        train_acc,
            'val_acc':          val_acc,
            'test_acc':         test_acc,
            'weight_norm':      _weight_norm(),
        })
        model.train()

    # snapshot at epoch 0 (or epoch_offset when resuming)
    model.eval()
    with torch.no_grad():
        init_loss = loss_fn(model(X_tr), y_tr).item()
    _take_snapshot(epoch_offset, init_loss)

    model.train()
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        logits = model(X_tr)
        loss   = loss_fn(logits, y_tr)
        loss.backward()
        opt.step()

        if ep % snapshot_every == 0 or ep == epochs:
            _take_snapshot(ep + epoch_offset, loss.item())

    model.eval()
    return model, snapshots


def load_model(model_cls, model_kwargs, name, device=None):
    """
    Load a model from MAGNITUDE_POTENTIAL_MODELS_DIR/<name>.pt.

    Parameters
    ----------
    model_cls    : class – e.g. MLPToyClassifier, MLPCifar10Classifier
    model_kwargs : dict  – constructor arguments, e.g. {'d': 784, 'k': 3}
    name         : str   – filename stem (without .pt)
    device       : torch.device or None

    Returns
    -------
    model : model_cls instance in eval() mode on device
    """
    if device is None:
        device = DEVICE
    path  = MAGNITUDE_POTENTIAL_MODELS_DIR / f'{name}.pt'
    model = model_cls(**model_kwargs)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model
