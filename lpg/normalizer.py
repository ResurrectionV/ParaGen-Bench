"""Per-key z-score normalization of checkpoint parameters.

For every key of the state dict we store the mean and standard deviation measured on the
checkpoint pool. `encode` maps raw parameters to normalized values, `decode` inverts it
with the stored statistics.

BatchNorm running variances are positive and heavy-tailed, so they are first mapped with a
log-pivot transform, following RPG:

    y = log(x / pivot + 0.05),   pivot = 0.95 * mean(x)

and the z-score is taken on y.
"""
from __future__ import annotations

from typing import Dict, Iterable, List

import torch
import torch.nn as nn


__all__ = ["KeyNormalizer"]

_LOG_OFFSET = 0.05
_MIN_STD = 1e-8


def _is_running_var(key: str) -> bool:
    return "running_var" in key


class KeyNormalizer(nn.Module):
    """Per-key z-score with stored statistics (buffers, not trained)."""

    def __init__(self, keys: Iterable[str]):
        super().__init__()
        self._keys: List[str] = list(keys)
        self._index = {k: i for i, k in enumerate(self._keys)}
        n = len(self._keys)
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("std", torch.ones(n))
        self.register_buffer("pivot", torch.ones(n))     # used by running_var keys only

    @classmethod
    def from_pool(cls, ckpts: List[Dict[str, torch.Tensor]]) -> "KeyNormalizer":
        """Measure the per-key statistics on a pool of filtered checkpoints."""
        if not ckpts:
            raise ValueError("empty checkpoint pool")
        keys = list(ckpts[0].keys())
        for c in ckpts[1:]:
            if list(c.keys()) != keys:
                raise ValueError("checkpoint keys differ across the pool")

        norm = cls(keys)
        for i, k in enumerate(keys):
            means, stds, pivots = [], [], []
            for c in ckpts:
                t = c[k].double()
                if _is_running_var(k):
                    pivot = max(0.95 * t.mean().item(), 1e-8)
                    t = torch.log(t / pivot + _LOG_OFFSET)
                    pivots.append(pivot)
                means.append(t.mean().item())
                stds.append(t.std(unbiased=False).item())
            norm.mean[i] = sum(means) / len(means)
            norm.std[i] = max(sum(stds) / len(stds), _MIN_STD)
            if pivots:
                norm.pivot[i] = sum(pivots) / len(pivots)
        return norm

    def encode(self, ckpt: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Raw parameters to normalized values."""
        out: Dict[str, torch.Tensor] = {}
        for k, t in ckpt.items():
            i = self._index[k]
            x = t.to(self.mean.dtype)
            if _is_running_var(k):
                x = torch.log(x / self.pivot[i] + _LOG_OFFSET)
            out[k] = (x - self.mean[i]) / self.std[i]
        return out

    def decode(self, ckpt: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Normalized values back to raw parameters."""
        out: Dict[str, torch.Tensor] = {}
        for k, t in ckpt.items():
            i = self._index[k]
            x = t * self.std[i] + self.mean[i]
            if _is_running_var(k):
                x = torch.clamp(torch.exp(x) - _LOG_OFFSET, min=1e-3) * self.pivot[i]
            out[k] = x
        return out

    def extra_repr(self) -> str:
        n_var = sum(_is_running_var(k) for k in self._keys)
        return f"n_keys={len(self._keys)}, running_var_keys={n_var}"
