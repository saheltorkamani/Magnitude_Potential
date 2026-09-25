"""
cifar100_train.py
=================
Train CIFAR-adapted ResNet50 on CIFAR-100, exactly matching Feldman & Zhang (2020).

Confirmed from their paper (Section A.1):
  Architecture  : ResNet50, CIFAR-adapted
                  → replace first 7×7 conv (stride 2) + maxpool
                    with a single 3×3 conv (stride 1, padding 1)
  Optimizer     : SGD, momentum=0.9  (no Nesterov — not mentioned)
  Batch size    : 512
  Base LR       : 0.4
  Epochs        : 160
  LR schedule   : linear warmup 0→0.4 for first 15% of total iterations,
                  then linear decay 0.4→0 for remaining 85%
  Augmentation  : random crop (pad=4) + random horizontal flip
  Preprocessing : images / 255.0  (NO per-channel mean/std normalisation)
  Target acc    : ~76% top-1 on full training set

Usage
-----
    python cifar100_train.py --out_dir ~/outputs/feldman_memorization --seed 0
"""

import sys, os, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from paths import TORCHVISION_DATA_DIR, GROKKING_DATA_DIR

# ── Exact hyperparameters from Feldman & Zhang (2020) ────────────────────────
EPOCHS       = 160
BATCH_SIZE   = 512
BASE_LR      = 0.4
MOMENTUM     = 0.9
WARMUP_FRAC  = 0.15      # first 15% of total iterations = linear warmup
SAVE_EVERY   = 10


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--out_dir',    type=str, default=str(GROKKING_DATA_DIR / 'feldman_memorization'))
    p.add_argument('--epochs',     type=int, default=EPOCHS)
    p.add_argument('--seed',       type=int, default=0)
    p.add_argument('--save_every', type=int, default=SAVE_EVERY)
    return p.parse_args()


# ── CIFAR-adapted ResNet50 ────────────────────────────────────────────────────
def build_resnet50_cifar(num_classes=100):
    """
    ResNet50 with CIFAR adaptation exactly as described in Feldman & Zhang (2020):
      'replace the first two layers (7×7 conv stride-2 + 3×3 maxpool stride-2)
       with a single 3×3 conv stride-1'
    """
    model = models.resnet50(weights=None)
    model.conv1   = nn.Conv2d(3, 64, kernel_size=3,
                               stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc      = nn.Linear(model.fc.in_features, num_classes)
    return model


# ── LR scheduler: linear warmup then linear decay ────────────────────────────
def build_scheduler(optimizer, total_steps):
    warmup_steps = int(total_steps * WARMUP_FRAC)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.0, 1.0 - progress)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ── Data loaders ─────────────────────────────────────────────────────────────
def get_loaders(batch_size, data_dir):
    """
    Preprocessing : ToTensor() → [0,1]  ≡ /255.0,  no per-channel normalisation.
    Augmentation  : RandomCrop(32, pad=4) + RandomHorizontalFlip.
    Matches Feldman's numpy.py data pipeline exactly.
    """
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
    ])
    train_ds = datasets.CIFAR100(root=str(data_dir), train=True,
                                  download=True, transform=train_tf)
    test_ds  = datasets.CIFAR100(root=str(data_dir), train=False,
                                  download=True, transform=test_tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=512,
                              shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = loss_sum = 0
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += criterion(logits, y).item() * len(y)
        correct  += (logits.argmax(1) == y).sum().item()
        total    += len(y)
    return correct / total, loss_sum / total


@torch.no_grad()
def get_train_logits(model, data_dir, device, batch_size=512):
    """Logits for all 50k training examples, NO augmentation, original order."""
    ds = datasets.CIFAR100(root=str(data_dir), train=True,
                            download=False, transform=transforms.ToTensor())
    loader = DataLoader(ds, batch_size=batch_size,
                        shuffle=False, num_workers=4, pin_memory=True)
    model.eval()
    logits_list, labels_list = [], []
    for x, y in loader:
        logits_list.append(model(x.to(device)).cpu())
        labels_list.append(y)
    return torch.cat(logits_list).numpy(), torch.cat(labels_list).numpy()


def main():
    args    = parse_args()
    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print('=== Feldman & Zhang (2020) — CIFAR-100 ResNet50 ===')
    print(f'Device      : {device}')
    print(f'Epochs      : {args.epochs}  |  Batch: {BATCH_SIZE}  |  Base LR: {BASE_LR}')
    print(f'LR schedule : linear warmup ({WARMUP_FRAC*100:.0f}%) then linear decay')
    print(f'Architecture: ResNet50, CIFAR-adapted (3×3 stride-1 first conv, no maxpool)')
    print(f'Preprocessing: /255.0 only — no per-channel normalisation')
    print(f'Seed        : {args.seed}')

    train_loader, test_loader = get_loaders(BATCH_SIZE, TORCHVISION_DATA_DIR)

    model     = build_resnet50_cifar(num_classes=100).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(),
                                lr=BASE_LR,
                                momentum=MOMENTUM,
                                nesterov=False)

    total_steps = args.epochs * len(train_loader)
    scheduler   = build_scheduler(optimizer, total_steps)

    snapshots   = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_correct = tr_total = tr_loss_sum = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss   = criterion(logits, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            tr_loss_sum += loss.item() * len(y)
            tr_correct  += (logits.argmax(1) == y).sum().item()
            tr_total    += len(y)

        tr_acc  = tr_correct / tr_total
        tr_loss = tr_loss_sum / tr_total
        va_acc, va_loss = evaluate(model, test_loader, device)

        print(f'Epoch {epoch:3d}/{args.epochs}  '
              f'tr_loss={tr_loss:.4f}  tr_acc={tr_acc*100:.1f}%  '
              f'va_loss={va_loss:.4f}  va_acc={va_acc*100:.1f}%  '
              f'lr={scheduler.get_last_lr()[0]:.5f}')

        if epoch % args.save_every == 0 or epoch == args.epochs:
            train_logits, train_labels = get_train_logits(
                model, TORCHVISION_DATA_DIR, device)
            snapshots.append(dict(
                epoch            = epoch,
                train_acc        = tr_acc,
                val_acc          = va_acc,
                train_loss       = tr_loss,
                val_loss         = va_loss,
                train_logits     = train_logits,   # [50000, 100]
                labels           = train_labels,   # [50000]
                model_state_dict = {k: v.cpu() for k, v in
                                    model.state_dict().items()},
            ))
            snap_path = out_dir / f'snapshots_cifar100_resnet50_seed{args.seed}.pt'
            torch.save(snapshots, snap_path)
            print(f'  Saved → {snap_path}')

    print(f'\nFinal  tr_acc={tr_acc*100:.1f}%  va_acc={va_acc*100:.1f}%')


if __name__ == '__main__':
    main()
