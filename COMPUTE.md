# Compute Requirements

All experiments were run on a single NVIDIA A40 (48 GB VRAM).

---

## VRAM

The dominant cost is inverting the N×N similarity matrix.
Peak VRAM scales as **N² × dtype bytes** (independent of feature dimension D).

| N (training samples) | float64 | float32 |
|----------------------|---------|---------|
| 5,000                | ~0.6 GB | ~0.3 GB |
| 10,000               | ~2.4 GB | ~1.2 GB |
| 30,000               | ~22 GB  | ~11 GB  |

**float32** halves VRAM but requires t ≤ 1.0 to avoid numerical issues
(see `FLOAT32_TIPS.md`). Toy datasets are small enough that float64 is fine
on any GPU.

---

## RAM and GPU per Experiment

| Experiment                  | GPU VRAM | System RAM | CPUs |
|-----------------------------|----------|------------|------|
| Toy Gaussian                | < 1 GB   | 16 GB      | 4    |
| Modular grokking (MLP)      | < 1 GB   | 16 GB      | 4    |
| Power grokking (Transformer)| < 1 GB   | 32 GB      | 4    |
| Nanda grokking (Transformer)| < 1 GB   | 32 GB      | 4    |
| CIFAR-100 grokking (MP)     | ~10 GB   | 32 GB      | 4    |
| CIFAR-100 grokking (anti-NC)| ~10 GB   | 48 GB      | 4    |

---

## CPU-only

The toy Gaussian experiment runs in minutes on CPU. All other experiments
require a GPU for the neural network training phase; the magnitude potential
computation is also GPU-accelerated via PyTorch.
