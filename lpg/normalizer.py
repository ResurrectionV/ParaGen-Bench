"""LearnableNormalizer — per-key affine, jointly optimised with the VAE.

Replaces the offline `compute_stats` + `normalize_ckpt` recipe used by
PDiff / RPG. For each key in the state-dict we hold:

    β  ∈ ℝ                  shift   (init from collect-pool mean)
    log_γ ∈ ℝ               scale   (γ = softplus(log_γ) > 0; init from std)

`encode(filtered_dict)` produces a normalised dict suitable for tokenisation.
`decode(normalised_dict)` reverses it to raw parameter space.

Positive-only keys (running_var) get a softplus⁻¹ pre-pass so the rest of the
pipeline always operates in unconstrained ℝ — no log-pivot magic constants.

The whole thing is an `nn.Module`, so its β / log_γ are saved with the model
and tracked by the optimiser.
"""
from __future__ import annotations

from typing import Dict, Iterable, List

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = ["LearnableNormalizer", "is_positive_key"]


def is_positive_key(key: str) -> bool:
    """Keys whose values must stay positive — currently only `running_var`."""
    return "running_var" in key


def _softplus_inv(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Inverse of softplus, numerically stable: log(exp(x) - 1)."""
    return torch.log(torch.expm1(x.clamp_min(eps)))


def _key_to_modid(key: str) -> str:
    """nn.ParameterDict keys can't contain '.' — sanitise."""
    return key.replace(".", "·")


class LearnableNormalizer(nn.Module):
    """Per-key learnable affine normaliser.

    Args:
        keys              : list of state-dict keys to learn affine for
        init_means/stds   : per-key (mean, std) computed once from the collect
                            pool — used only for initialisation (gradients
                            update them afterwards)
    """

    def __init__(
        self,
        keys: Iterable[str],
        init_means: Dict[str, float] = None,
        init_stds:  Dict[str, float] = None,
    ):
        super().__init__()
        keys = list(keys)
        self._keys = keys                                       # python list, ordered
        init_means = init_means or {k: 0.0 for k in keys}
        init_stds  = init_stds  or {k: 1.0 for k in keys}

        self.beta = nn.ParameterDict()
        self.log_gamma = nn.ParameterDict()
        for k in keys:
            kk = _key_to_modid(k)
            mean = float(init_means.get(k, 0.0))
            std = max(float(init_stds.get(k, 1.0)), 1e-6)
            # γ = softplus(log_γ); init log_γ = softplus⁻¹(std)
            log_gamma_init = math.log(math.expm1(std))
            self.beta[kk] = nn.Parameter(torch.tensor(mean, dtype=torch.float32))
            self.log_gamma[kk] = nn.Parameter(torch.tensor(log_gamma_init,
                                                           dtype=torch.float32))

    @property
    def keys_list(self) -> List[str]:
        return list(self._keys)

    # -------- encode / decode ---------------------------------------------- #
    def encode(self, ckpt: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """raw state_dict → normalised dict (each value in ~unit-Gaussian range)."""
        out: Dict[str, torch.Tensor] = {}
        for k, t in ckpt.items():
            kk = _key_to_modid(k)
            beta = self.beta[kk]
            gamma = F.softplus(self.log_gamma[kk]) + 1e-8
            x = t.to(beta.dtype)
            if is_positive_key(k):
                x = _softplus_inv(x)                            # (0, ∞) → ℝ
            out[k] = (x - beta) / gamma
        return out

    def decode(self, ckpt: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """normalised dict → raw state_dict (inverse of encode)."""
        out: Dict[str, torch.Tensor] = {}
        for k, t in ckpt.items():
            kk = _key_to_modid(k)
            beta = self.beta[kk]
            gamma = F.softplus(self.log_gamma[kk]) + 1e-8
            x = t * gamma + beta
            if is_positive_key(k):
                x = F.softplus(x).clamp_min(1e-6)               # ℝ → (0, ∞)
            out[k] = x
        return out

    # -------- factory: init from a list of filtered ckpts ------------------ #
    @classmethod
    def from_collect(cls, filtered_ckpts: List[Dict[str, torch.Tensor]]) -> "LearnableNormalizer":
        """Init β/γ per-key from the empirical (mean, std) of `filtered_ckpts`.
        Positive keys are passed through softplus⁻¹ before stats are computed.
        """
        if not filtered_ckpts:
            raise ValueError("empty filtered_ckpts")
        keys = list(filtered_ckpts[0].keys())
        for c in filtered_ckpts[1:]:
            if list(c.keys()) != keys:
                raise ValueError("ckpt key sets differ across the pool")

        init_means: Dict[str, float] = {}
        init_stds: Dict[str, float] = {}
        for k in keys:
            stacked = torch.stack(
                [
                    (_softplus_inv(c[k]) if is_positive_key(k) else c[k]).flatten()
                    for c in filtered_ckpts
                ],
                dim=0,
            )
            init_means[k] = float(stacked.mean().item())
            init_stds[k]  = max(float(stacked.std(unbiased=False).item()), 1e-6)
        return cls(keys=keys, init_means=init_means, init_stds=init_stds)

    # -------- diagnostics -------------------------------------------------- #
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def extra_repr(self) -> str:
        return f"n_keys={len(self._keys)}  trainable_params={self.num_params()}"
