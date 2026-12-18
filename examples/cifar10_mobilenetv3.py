"""Example task: CIFAR-10 with timm `mobilenetv3_large_100` (MobileNetV3-Large).

Defines the contract every task module needs:

    NAME           : str         — human-readable tag
    CKPT_DIR       : Path        — directory of collect ckpts (*.pth)
    PROMPT         : str         — fixed text for Stage-2 (single-prompt setting)
    SAMPLE_PROMPTS : list[str]   — paraphrases used at sample time
    EXCLUDE_KEYS   : tuple[str]  — keys to skip in tokenisation (e.g. huge embeddings)

    build_target_model(device)    -> nn.Module             # eval-only
    make_test_loader()            -> DataLoader            # downstream eval
    evaluate(model, loader, dev)  -> {"acc": float, ...}   # the metric you care about

The trainer/sampler scripts pick up these symbols by `--example
cifar10_mobilenetv3`. To add a new task, copy this file, rename, and adapt.

Paths are resolved from environment variables so users can drop their own data
without editing the file:
    LPG_CIFAR10_MOBILENETV3_CKPT_DIR  — collect ckpts directory  (required)
    LPG_DATA_ROOT                     — torchvision dataset root (default: ./data)
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset


NAME = "cifar10_mobilenetv3"

CKPT_DIR = Path(os.environ.get(
    "LPG_CIFAR10_MOBILENETV3_CKPT_DIR",
    "./data/cifar10_mobilenetv3/checkpoint",
))

PROMPT = "CIFAR-10 image classification, MobileNetV3-Large backbone, 10-way head"

SAMPLE_PROMPTS = [
    "CIFAR-10 image classification, MobileNetV3-Large backbone, 10-way head",
    "MobileNetV3-Large finetuned on CIFAR-10 for 10-class image recognition",
    "compact mobile CNN classifier on 32x32 CIFAR-10 images, 10 categories",
    "10-way image classifier built on MobileNetV3-Large for CIFAR-10",
    "CIFAR-10 weights MobileNetV3 4 million parameter mobile network",
    "small mobile-friendly classifier on CIFAR-10, MobileNetV3 large variant",
    "MobileNetV3-Large for tiny image classification CIFAR-10 ten classes",
    "CIFAR-10 finetuned mobilenetv3_large_100 timm checkpoint weights",
]

EXCLUDE_KEYS: tuple = ()


def build_target_model(device: torch.device) -> nn.Module:
    """timm MobileNetV3-Large with a 10-way classifier head, eval mode."""
    import timm
    m = timm.create_model("mobilenetv3_large_100", pretrained=False)
    m.classifier = nn.Linear(1280, 10)
    return m.to(device).eval()


def make_test_loader(
    data_root: str = os.environ.get("LPG_DATA_ROOT", "./data"),
    batch_size: int = 256,
    n_subset: int = 1024,
) -> DataLoader:
    """CIFAR-10 test loader with ImageNet-style normalisation + 224×224 resize."""
    import torchvision
    import torchvision.transforms as T
    tfm = T.Compose([
        T.Resize(224),
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    full = torchvision.datasets.CIFAR10(data_root, train=False,
                                         download=False, transform=tfm)
    if n_subset is not None and n_subset < len(full):
        full = Subset(full, list(range(n_subset)))
    return DataLoader(full, batch_size=batch_size, shuffle=False,
                      num_workers=2, pin_memory=True)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device) -> dict:
    """Return {'acc': top-1 accuracy fraction}."""
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        correct += (logits.argmax(-1) == y).sum().item()
        total += y.numel()
    return {"acc": correct / max(1, total)}
