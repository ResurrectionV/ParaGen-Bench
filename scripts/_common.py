"""Helpers shared by train_stage1.py, train_stage2.py and generate.py."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_example(name: str):
    """Load `examples/<name>.py` as a module."""
    p = REPO_ROOT / "examples" / f"{name}.py"
    if not p.is_file():
        raise FileNotFoundError(f"no example task at {p}")
    spec = importlib.util.spec_from_file_location(f"lpg_example_{name}", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_ckpt_state_dict(path: Path) -> dict:
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    elif isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    return sd


def merge_with_oracle(generated: dict, oracle: dict) -> dict:
    """Build a full state_dict for strict_load: take non-float / scalar buffers
    from `oracle`, and override every other key with `generated`.
    """
    full = {k: v for k, v in oracle.items()}
    for k, v in generated.items():
        full[k] = v.to(torch.float32)
    return full
