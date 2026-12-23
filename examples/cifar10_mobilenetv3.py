"""Example task: CIFAR-10 with timm `mobilenetv3_large_100` (MobileNetV3-Large).

A task module defines:

    NAME           : str         name of the task
    CKPT_DIR       : Path        directory of pool checkpoints (*.pth)
    TRAIN_PROMPTS  : list[str]   prompts sampled during Stage 2 training
    VAL_PROMPTS    : list[str]   validation prompts
    TEST_PROMPTS   : list[str]   held-out prompts used at generation time
    EXCLUDE_KEYS   : tuple[str]  state-dict keys to leave out of generation

    build_target_model(device)    -> nn.Module
    make_test_loader()            -> DataLoader
    evaluate(model, loader, dev)  -> {"acc": float}

The scripts load it with `--example cifar10_mobilenetv3`. To add a task, copy this file and
adapt it.

Paths come from environment variables:
    LPG_CIFAR10_MOBILENETV3_CKPT_DIR   pool checkpoint directory (required)
    LPG_CIFAR10_MOBILENETV3_PROMPTS    prompt JSON of the benchmark (required)
    LPG_DATA_ROOT                      torchvision dataset root (default: ./data)
"""
from __future__ import annotations

import json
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

PROMPT_FILE = Path(os.environ.get(
    "LPG_CIFAR10_MOBILENETV3_PROMPTS",
    "./data/cifar10_mobilenetv3/prompts.json",
))

# The benchmark provides 50 prompts per architecture-dataset pair, split 30 / 10 / 10.
_prompts = json.loads(PROMPT_FILE.read_text())
TRAIN_PROMPTS = list(_prompts["train"])
VAL_PROMPTS = list(_prompts["val"])
TEST_PROMPTS = list(_prompts["test"])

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
    n_subset: int | None = None,
) -> DataLoader:
    """CIFAR-10 test loader with ImageNet-style normalization + 224x224 resize."""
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
    """Top-1 accuracy as a fraction."""
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        correct += (logits.argmax(-1) == y).sum().item()
        total += y.numel()
    return {"acc": correct / max(1, total)}
