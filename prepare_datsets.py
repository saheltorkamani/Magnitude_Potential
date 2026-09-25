"""
prepare_datsets.py
==================
Data loaders for supported datasets.

make_gaussians   – k isotropic Gaussian classes in d dimensions
load_cifar10     – CIFAR-10 flattened to [N, 3072], float32 in [0,1]
"""


import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from torchvision import datasets
from paths import TORCHVISION_DATA_DIR

def _check_cuda():
    try:
        torch.cuda.init()
        return torch.cuda.device_count() > 0
    except Exception:
        return False

DEVICE = torch.device('cuda' if _check_cuda() else 'cpu')



# ── CIFAR-10 class names ───────────────────────────────────────────────────────

_CIFAR10_NAMES = {
    0: 'airplane', 1: 'automobile', 2: 'bird',  3: 'cat',  4: 'deer',
    5: 'dog',      6: 'frog',       7: 'horse', 8: 'ship', 9: 'truck',
}


# ── data generation ───────────────────────────────────────────────────────────

def make_gaussians(k, d, n_per_class=200, spread=2.0, std=1.0, seed=0):
    """
    Generate k isotropic Gaussian classes in d dimensions.

    Parameters
    ----------
    k           : int   – number of classes
    d           : int   – embedding dimension
    n_per_class : int   – points per class
    spread      : float – std of class-centre distribution
    std         : float – within-class std
    seed        : int

    Returns
    -------
    X       : torch.Tensor [k*n_per_class, d]
    labels  : torch.Tensor [k*n_per_class], dtype=long  (values 0..k-1)
    centers : torch.Tensor [k, d]
    """
    torch.manual_seed(seed)
    centers = torch.randn(k, d) * spread
    X_list, y_list = [], []
    for c, center in enumerate(centers):
        pts = torch.randn(n_per_class, d) * std + center
        X_list.append(pts)
        y_list.append(torch.full((n_per_class,), c, dtype=torch.long))
    return torch.cat(X_list), torch.cat(y_list), centers


def make_modular_arithmetic(p=37, seed=0):
    """
    Generate modular addition dataset following arXiv:2511.01938.

    Reference
    ---------
    "The Geometry of Grokking: Norm Minimization on the Zero-Loss Manifold"
    arXiv:2511.01938, Section 7.1.

    Dataset definition (verbatim from the paper):
        D = {(a, b, c) | 0 ≤ a ≤ b < p,  c = (a + b) mod p}
        k = p(p+1)/2 unique samples

    Input encoding (verbatim):
        X_i = e_{a_i} + e_{b_i}   (sum of i-th unit vectors in R^p)

    so X has shape [k, p] with values in {0, 1, 2}
    (value 2 at position a when a == b, i.e. e_a + e_a).

    Parameters
    ----------
    p    : int – prime modulus (default 37, as in arXiv:2511.01938 §7.3)
    seed : int – kept for API consistency (data is fully deterministic)

    Returns
    -------
    X      : torch.Tensor [p*(p+1)//2, p], float32
    labels : torch.Tensor [p*(p+1)//2],    long  (values 0 … p-1)
    """
    pairs  = [(a, b) for a in range(p) for b in range(a, p)]
    labels = torch.tensor([(a + b) % p for a, b in pairs], dtype=torch.long)

    X = torch.zeros(len(pairs), p)
    for i, (a, b) in enumerate(pairs):
        X[i, a] += 1.0   # e_{a_i}
        X[i, b] += 1.0   # e_{b_i}  (adds to same position when a == b)
    return X, labels


def load_cifar10(classes=None, n_per_class=None, seed=0):
    """
    Load CIFAR-10 training split and flatten images to [N, 3072].

    Parameters
    ----------
    classes     : list[int] or None – class-index subset (0-9); None = all 10
    n_per_class : int or None       – cap per class; None = all available
    seed        : int

    Returns
    -------
    X      : torch.Tensor [N, 3072], float32 in [0, 1]
    labels : torch.Tensor [N], long  (original class indices 0-9)
    """


    dataset = datasets.CIFAR10(
        root=str(TORCHVISION_DATA_DIR),
        train=True, download=True,
    )
    X_all = torch.tensor(dataset.data, dtype=torch.float32) / 255.0  # [50000, 32, 32, 3] HWC
    X_all = X_all.permute(0, 3, 1, 2)                                # [50000, 3, 32, 32] CHW
    X_all = X_all.reshape(-1, 3 * 32 * 32)                           # [50000, 3072] CHW flat
    y_all = torch.tensor(dataset.targets, dtype=torch.long)

    return _subset_by_class(X_all, y_all, classes, n_per_class, seed)


def load_cifar10_traintest(classes=None, n_per_class=None, seed=0):
    """
    Load CIFAR-10 using the official train/test split (50k train, 10k test).
    Matches arXiv:2509.17738 experimental setup exactly.

    Returns
    -------
    X_train : torch.Tensor [50000, 3072], float32 in [0, 1]
    y_train : torch.Tensor [50000], long
    X_test  : torch.Tensor [10000, 3072], float32 in [0, 1]
    y_test  : torch.Tensor [10000], long
    """
    def _load_split(train):
        ds = datasets.CIFAR10(
            root=str(TORCHVISION_DATA_DIR),
            train=train, download=True,
        )
        X = torch.tensor(ds.data, dtype=torch.float32) / 255.0  # [N, 32, 32, 3] HWC
        X = X.permute(0, 3, 1, 2)                                # [N, 3, 32, 32] CHW
        X = X.reshape(-1, 3 * 32 * 32)                           # [N, 3072] CHW flat
        y = torch.tensor(ds.targets, dtype=torch.long)
        return X, y

    X_train, y_train = _load_split(train=True)
    X_test,  y_test  = _load_split(train=False)

    X_train, y_train = _subset_by_class(X_train, y_train, classes, n_per_class, seed)
    X_test,  y_test  = _subset_by_class(X_test,  y_test,  classes, None,        seed)

    return X_train, y_train, X_test, y_test


def _subset_by_class(X, y, classes, n_per_class, seed):
    """
    Filter to selected classes and cap samples per class.
    Labels retain their original integer values (no remapping).
    """
    rng = torch.Generator()
    rng.manual_seed(seed)

    if classes is not None:
        mask = torch.zeros(len(y), dtype=torch.bool)
        for c in classes:
            mask |= (y == c)
        X, y = X[mask], y[mask]

    if n_per_class is not None:
        X_list, y_list = [], []
        for c in torch.unique(y).tolist():
            idx = (y == c).nonzero(as_tuple=True)[0]
            if len(idx) > n_per_class:
                perm = torch.randperm(len(idx), generator=rng)[:n_per_class]
                idx  = idx[perm]
            X_list.append(X[idx])
            y_list.append(y[idx])
        X = torch.cat(X_list)
        y = torch.cat(y_list)

    return X, y
