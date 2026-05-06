"""Stage-2: Projector — frozen text encoder embedding → TokenVAE latent μ.

Trained on (prompt, target_ckpt) pairs. At inference, prompt → projector → μ →
TokenVAE.decode → tokens → state_dict.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


__all__ = ["Projector"]


class Projector(nn.Module):
    """MLP that maps a text-encoder hidden state to a TokenVAE latent vector."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        d_hidden: int = 4096,
        n_hidden: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        layers = [nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.GELU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        for _ in range(n_hidden):
            layers += [nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden), nn.GELU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        self.trunk = nn.Sequential(*layers)
        self.mu_head = nn.Linear(d_hidden, d_out)
        self.d_in, self.d_out, self.d_hidden = d_in, d_out, d_hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mu_head(self.trunk(x))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
