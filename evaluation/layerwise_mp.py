"""
layerwise_mp.py
===============
Compute magnitude potential ratio at every intermediate layer of a trained
classifier, from the raw input through to the final logits.

Forward hooks are registered on every ReLU module so that activations are
captured after each non-linear transformation.  The input and the final
logit tensor are added as the first and last entries respectively.

Public API
----------
get_layer_representations    – collect {layer_name: Tensor [N, d_layer]}
compute_mp_ratio_from_reps   – MP ratio scores [N] at each layer from cached reps (no forward pass)
compute_layerwise_mp_ratio   – MP ratio scores [N] at each layer (runs forward pass internally)
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from collections import OrderedDict

import torch
import torch.nn as nn

from train import _to_tensor
from prepare_datsets import DEVICE
from magnitude_potential import MagnitudePotential


# ── layer representation extraction ───────────────────────────────────────────

def get_layer_representations(model, X, device=None):
    """
    Collect activations at the input, every post-ReLU layer, and the final
    logit output.

    Uses forward hooks so the function is architecture-agnostic: it works
    with MLPToyClassifier, MLPCifar10Classifier, and TransformerModArith
    without any model-specific code.

    Layer naming:
      'input'   – raw feature tensor X
      'relu_0'  – output of the first  ReLU in the model (first hidden layer)
      'relu_1'  – output of the second ReLU (second hidden layer)
      ...
      'output'  – final logits (before softmax)

    Parameters
    ----------
    model  : nn.Module  – trained model in eval() mode
    X      : torch.Tensor [N, D]
    device : torch.device or None

    Returns
    -------
    OrderedDict {layer_name: torch.Tensor [N, d_layer]}
        ordered from input → ... → output
    """
    if device is None:
        device = DEVICE

    model = model.to(device).eval()
    X_t   = _to_tensor(X, torch.float32, device)

    activations = {}
    hooks       = []
    relu_count  = [0]

    for _, module in model.named_modules():
        if isinstance(module, nn.ReLU):
            def _make_hook(idx):
                def _hook(mod, inp, out):
                    activations[f'relu_{idx}'] = out.detach()
                return _hook
            hooks.append(module.register_forward_hook(_make_hook(relu_count[0])))
            relu_count[0] += 1

    with torch.no_grad():
        logits = model(X_t)

    for h in hooks:
        h.remove()

    result = OrderedDict()
    result['input'] = X_t.detach()
    for key in sorted(activations):
        result[key] = activations[key]
    result['output'] = logits.detach()

    return result


# ── MP ratio from precomputed representations ─────────────────────────────────

def compute_mp_ratio_from_reps(reps, y_train, t=1.0, mode='global_ratio',
                                device=None):
    """
    Compute per-training-sample MP ratio scores at every layer from precomputed
    layer representations.

    Identical logic to compute_layerwise_mp_ratio but skips the model forward
    pass, so cached representations can be reused across multiple t values
    without re-running the model.

    Parameters
    ----------
    reps     : OrderedDict {layer_name: Tensor [N, d_layer]}
    y_train  : torch.Tensor [N], long
    t        : float
    mode     : str   – 'global_ratio', 'outclass_ratio', or 'additive_ratio'
    device   : torch.device or None

    Returns
    -------
    OrderedDict {layer_name: torch.Tensor [N]}
    """
    if device is None:
        device = DEVICE

    y = _to_tensor(y_train, torch.long, device)

    results = OrderedDict()
    for layer_name, features in reps.items():
        features = features.to(device)
        mp    = MagnitudePotential(features, device=device, classes=y)
        ratio = torch.zeros(len(y), device=device)

        for c in torch.unique(y).tolist():
            idx        = (y == c).nonzero(as_tuple=True)[0]
            ratio[idx] = mp.magnitude_potential_ratio(
                features[idx], class_label=c, t=t, mode=mode
            ).float()

        results[layer_name] = ratio.cpu()

    return results


# ── layer-wise MP ratio ────────────────────────────────────────────────────────

def compute_layerwise_mp_ratio(model, X_train, y_train,
                                t=1.0, mode='global_ratio', device=None):
    """
    Compute per-training-sample MP ratio scores at every layer of the model,
    from the raw input through to the final logits.

    At each layer l, a fresh MagnitudePotential is built on the layer-l
    representations of the training set, and MP ratio scores are computed
    per class using leave-one-out (loo=True by default).

    Parameters
    ----------
    model    : nn.Module
    X_train  : torch.Tensor [N, D]
    y_train  : torch.Tensor [N], long
    t        : float
    mode     : str   – 'global_ratio', 'outclass_ratio', or 'additive_ratio'
    device   : torch.device or None

    Returns
    -------
    OrderedDict {layer_name: torch.Tensor [N]}
    """
    if device is None:
        device = DEVICE

    y = _to_tensor(y_train, torch.long, device)
    reps = get_layer_representations(model, X_train, device=device)

    results = OrderedDict()
    for layer_name, features in reps.items():
        mp    = MagnitudePotential(features, device=device, classes=y)
        ratio = torch.zeros(len(y), device=device)

        for c in torch.unique(y).tolist():
            idx        = (y == c).nonzero(as_tuple=True)[0]
            ratio[idx] = mp.magnitude_potential_ratio(
                features[idx], class_label=c, t=t, mode=mode
            ).float()

        results[layer_name] = ratio.cpu()

    return results
