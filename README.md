# Magnitude Potential

Per-point typicality measure for labelled datasets based on magnitude weights.
Used to study generalisation, memorisation, and grokking in neural networks.

## Structure

- `magnitude.py` — similarity matrix, weights, magnitude computation
- `magnitude_potential.py` — per-point MP scores, LOO correction, FittedMP
- `experiment_cache.py` — hierarchical result caching
- `train.py`, `prepare_datsets.py`, `setup_env.py` — training loop, data loading, notebook preamble
- `paths.py` — all output/figure paths
- `architectures/` — MLP and Transformer model definitions
- `evaluation/` — confidence, memorization, layerwise MP, plotting
- `grokking/` — grokking analysis utilities (modular arithmetic experiments)
- `feldman/` — CIFAR-100 Feldman memorization comparison scripts
- `anti_nc/` — anti-Neural-Collapse training and MP trajectory utilities
- `notebooks/` — experiment notebooks organised by topic (`cifar10/`, `toy/`, `grokking/`, `feldman/`, `anti_nc/`)
- `distributions/` — magnitude vs. sample size convergence scripts

## Grokking models

Three settings are used for grokking experiments, all on modular addition $(a+b) \bmod p$:

- **Modular MLP** — two-layer ReLU MLP, $p=37$, SGD, MSE loss, 70% train split. Based on *The Geometry of Grokking* ([arXiv:2511.01938](https://arxiv.org/abs/2511.01938)).
- **Power et al.** — 1-layer Transformer ($d=128$, 4 heads), $p=97$, AdamW, cross-entropy, 50% train split ([arXiv:2201.02177](https://arxiv.org/abs/2201.02177)).
- **Nanda et al.** — same Transformer architecture, $p=113$, AdamW, 30% train split ([arXiv:2301.05217](https://arxiv.org/abs/2301.05217)).

## Feldman memorization experiment

CIFAR-100 trained with a ResNet-50 (CIFAR-adapted: 3×3 stride-1 first conv, no maxpool) to replicate the memorization scores of Feldman & Zhang (2020). Training uses SGD (momentum=0.9, no weight decay), batch size 512, 160 epochs, linear warmup for the first 15% of iterations then linear decay from base lr=0.4. MP ratio is compared against the published per-sample memorization scores from the official release ([arXiv:2008.03703](https://arxiv.org/abs/2008.03703)).

## Anti-NC experiment

CIFAR-10 trained with ResNet-18 (unmodified torchvision, no pretrained weights) using the anti-Neural-Collapse regulariser of Kothapalli et al. ([arXiv:2509.17738](https://arxiv.org/abs/2509.17738)). Loss: $L = L_\text{CE} - \lambda \cdot \text{NCC}$ where NCC measures within-class spread relative to between-class separation and $\lambda = 10^{-3}$. Training uses SGD (lr=0.01, momentum=0.9, no weight decay), batch size 64, 400 epochs with snapshots every 5 epochs. MP ratio is tracked across training to study how anti-collapse regularisation affects per-sample typicality.

## Data download

### CIFAR-10 and CIFAR-100
Downloaded automatically by `torchvision` on first run.  
To pre-download manually:
```python
import torchvision
torchvision.datasets.CIFAR10(root='data/', download=True)
torchvision.datasets.CIFAR100(root='data/', download=True)
```

### Feldman–Zhang memorization scores
Download `cifar100_infl_matrix.npz` from the official release and place it under
`outputs/Magnitude_Potential/grokking/feldman_memorization/`:
```bash
wget https://storage.googleapis.com/feldman_memorization/cifar100_infl_matrix.npz \
     -P outputs/Magnitude_Potential/grokking/feldman_memorization/
```
Source: Feldman & Zhang (2020), *What Neural Networks Memorize and Why*
([arXiv:2008.03703](https://arxiv.org/abs/2008.03703)), CC-BY 4.0.

### Modular arithmetic (grokking)
No download required — data is generated synthetically at runtime by
`prepare_datasets.py` using the configured prime $p$ and train split.

## Environment

Two conda environment files are provided:

- **`env_mag.yaml`** — CPU-only; for lightweight tasks (toy experiments, plotting, local development)
- **`env_mag_gpu.yaml`** — GPU (CUDA 12.4); required for all training experiments; use on the cluster

```bash
# GPU (cluster / A40)
conda env create -f env_mag_gpu.yaml
conda activate env_mag_gpu

# CPU-only (local)
conda env create -f env_mag.yaml
conda activate env_mag
```

To verify the GPU is visible after activating `env_mag_gpu`:
```python
import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```
## Float32 Magnitude Potential 

The default `MagnitudePotential` class computes the similarity matrix and its
inverse in **float64** (8 bytes per element). For large datasets this is the
main VRAM bottleneck. `MagnitudePotentialFP32` uses **float32** (4 bytes),
halving peak VRAM at the cost of reduced numerical precision.

## Requirements

PyTorch with CUDA. All notebooks assume a GPU is available.
See `COMPUTE.md` for per-experiment VRAM and RAM requirements.
