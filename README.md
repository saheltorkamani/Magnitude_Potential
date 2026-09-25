# Magnitude Potential

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)

Official code for the paper:

> **Generalization in Neural Networks Through the Lens of Magnitude Potential**  
> *NeurIPS 2026*

Magnitude Potential (MP) is a **per-point typicality measure** for labelled datasets, derived from the *magnitude weights* of metric spaces. By comparing a point's potential within its own class to its potential over the whole dataset (or over the other classes), the **MP ratio** separates typical class members from boundary, atypical, and mislabelled points. A tunable **scale parameter t** controls the trade-off between global structure (small t) and local detail (large t).

We use MP to study **generalisation, memorisation, and grokking** in neural networks.

This repository includes:
- **Core library** — `magnitude.py` and `magnitude_potential.py` (MP scores, leave-one-out correction, fitted MP for held-out data)
- **Grokking** experiments on modular arithmetic (MLP and Transformer settings)
- **Memorisation** comparison against the Feldman & Zhang (2020) CIFAR-100 scores
- **Anti-Neural-Collapse** experiments on CIFAR-10
- **Toy** Gaussian experiments

---

## Installation

**Conda (recommended):**

```bash
# GPU training (CUDA 12.4) — required for all training experiments
conda env create -f env_mag_gpu.yaml
conda activate env_mag_gpu

# CPU only — toy experiments, plotting, local development
conda env create -f env_mag.yaml
conda activate env_mag
```

Verify the GPU is visible:

```python
import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

---

## Project Structure

```
Magnitude_Potential/
├── magnitude.py               # Similarity matrix, magnitude weights, magnitude
├── magnitude_potential.py     # MagnitudePotential, FittedMagnitudePotential (+ FP32 variants)
├── experiment_cache.py        # Hierarchical result caching
├── train.py                   # Training loop
├── prepare_datsets.py         # Data loading (CIFAR, modular arithmetic, toy)
├── setup_env.py               # Shared notebook preamble
├── paths.py                   # Centralised output / figure paths
├── architectures/             # MLP (toy, modular, CIFAR-10) and grokking Transformer
├── evaluation/                # Confidence, memorisation, layer-wise MP, risk, plotting
├── grokking/                  # Grokking analysis (change detection, flatness)
├── feldman/                   # CIFAR-100 ResNet-50 training + memorisation comparison
├── anti_nc/                   # Anti-Neural-Collapse training and MP trajectories
├── notebooks/
│   ├── toy/                   # Synthetic Gaussian experiments
│   ├── grokking/              # Modular MLP, Power et al., Nanda et al., toy grokking
│   ├── feldman/               # CIFAR-100 memorisation comparison
│   └── anti_nc/               # CIFAR-10 standard vs. anti-NC training
├── env_mag.yaml               # Conda env (CPU)
├── env_mag_gpu.yaml           # Conda env (GPU)
├── COMPUTE.md                 # Per-experiment VRAM / RAM requirements
└── LICENSES.md                # Third-party dataset and library licences
```

---

## Core Usage

Run from the repository root:

```python
import torch
from magnitude_potential import MagnitudePotential, FittedMagnitudePotential

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# X: [N, D] features (e.g. penultimate-layer embeddings), y: [N] integer labels
mp = MagnitudePotential(X, device, classes=y)

# MP ratio for training points (leave-one-out applied per point)
#   mode='global_ratio'   : in-class / global potential      (default)
#   mode='outclass_ratio' : in-class / out-of-class potential
ratio = mp.magnitude_potential_ratio(X[y == 0], class_label=0, t=1.0)

# Held-out points: fit weights once, then evaluate any number of queries
fmp = FittedMagnitudePotential(mp).fit(t=1.0)
test_ratio = fmp.mp_ratio_for_set(X_test, y_test, mode='global_ratio')
```

**Interpreting the ratio (`global_ratio`):** values near **1** indicate a typical class member; values near **0** indicate a point that sits in a dense region of the dataset but is sparse within its own class (boundary, overlapping, or likely mislabelled).

### Float32 mode

`MagnitudePotential` computes the similarity matrix and its inverse in **float64**. For large N this is the main VRAM bottleneck (memory scales as N²). `MagnitudePotentialFP32` / `FittedMagnitudePotentialFP32` use **float32**, halving peak VRAM at the cost of precision — keep **t ≤ 1.0** to avoid numerical issues. See [COMPUTE.md](COMPUTE.md) for figures.

---

## Experiments

### Grokking

Three settings, all on modular addition $(a+b) \bmod p$:

| Setting | Model | $p$ | Optimiser | Loss | Train split | Notebook |
|---|---|---|---|---|---|---|
| **Modular MLP** ([arXiv:2511.01938](https://arxiv.org/abs/2511.01938)) | 2-layer ReLU MLP | 37 | SGD | MSE | 70% | `notebooks/grokking/modular_grokking.ipynb` |
| **Power et al.** ([arXiv:2201.02177](https://arxiv.org/abs/2201.02177)) | 1-layer Transformer ($d=128$, 4 heads) | 97 | AdamW | CE | 50% | `notebooks/grokking/power_grokking.ipynb` |
| **Nanda et al.** ([arXiv:2301.05217](https://arxiv.org/abs/2301.05217)) | same Transformer | 113 | AdamW | CE | 30% | `notebooks/grokking/nanda_grokking.ipynb` |

### Feldman memorisation

CIFAR-100 trained with a CIFAR-adapted ResNet-50 (3×3 stride-1 first conv, no max-pool) to replicate the memorisation scores of Feldman & Zhang (2020). SGD (momentum 0.9, no weight decay), batch size 512, 160 epochs, linear warm-up over the first 15% of iterations then linear decay from base lr 0.4. The MP ratio is compared against the published per-sample memorisation scores ([arXiv:2008.03703](https://arxiv.org/abs/2008.03703)).

Notebooks: `notebooks/feldman/`. Training script: `feldman/cifar100_train.py`.

### Anti-Neural-Collapse

CIFAR-10 trained with ResNet-18 (unmodified torchvision, no pretrained weights) using the anti-NC regulariser of Kothapalli et al. ([arXiv:2509.17738](https://arxiv.org/abs/2509.17738)): $L = L_\text{CE} - \lambda \cdot \text{NCC}$, with $\lambda = 10^{-3}$. SGD (lr 0.01, momentum 0.9, no weight decay), batch size 64, 400 epochs, snapshots every 5 epochs. The MP ratio is tracked across training to study how anti-collapse regularisation affects per-sample typicality.

Notebooks: `notebooks/anti_nc/` (`*_train` → train, `*_mp_fast` / `*_mp_slow` → MP analysis).

### Toy

`notebooks/toy/toy_potential_experiment.ipynb` — synthetic Gaussian experiments. Runs in minutes on CPU.

---

## Running Experiments

The primary entry points are the notebooks in `notebooks/<topic>/`. Each starts with:

```python
import sys, os
sys.path.insert(0, os.path.abspath('../..'))
from setup_env import *
```

To run a notebook as a script (e.g. on a cluster without Jupyter):

```bash
cd notebooks/grokking
jupyter nbconvert --to script power_grokking.ipynb --output power_grokking
python power_grokking.py
```

`setup_env.py` switches matplotlib to the `Agg` backend automatically when not running inside a notebook.

---

## Data

**CIFAR-10 / CIFAR-100** — downloaded automatically by `torchvision` into `data/` on first run. To pre-download:

```python
import torchvision
torchvision.datasets.CIFAR10(root='data/', download=True)
torchvision.datasets.CIFAR100(root='data/', download=True)
```

**Feldman–Zhang memorisation scores** — download `cifar100_infl_matrix.npz` (CC-BY 4.0) into the expected location:

```bash
wget https://storage.googleapis.com/feldman_memorization/cifar100_infl_matrix.npz \
     -P outputs/Magnitude_Potential/grokking/feldman_memorization/
```

**Modular arithmetic** — no download; generated at runtime from the configured prime $p$ and train split.

---

## Configuration

All output and figure paths are defined in `paths.py`, relative to the repository root:

| Path | Default |
|---|---|
| Datasets | `data/` |
| Results, models, caches | `outputs/Magnitude_Potential/` |
| Figures | `images/Magnitude_Potential/` |

Edit `paths.py` directly if your layout differs.

---

## Compute

All experiments were run on a single NVIDIA A40 (48 GB). The dominant cost is inverting the N×N similarity matrix. See [COMPUTE.md](COMPUTE.md) for per-experiment VRAM, RAM, and CPU requirements.

---

## Citation

We will add once public.

Third-party dataset and library licences are listed in [LICENSES.md](LICENSES.md).
