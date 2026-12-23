"""Stage 2: MLP projector from a prompt embedding to a Gaussian in the TokenVAE latent space.

Given the embedding h of a prompt, the projector predicts (mu, log_var). It is trained with the
VAE frozen (see scripts/train_stage2.py):

    L_proj = || W - Dec(mu) ||^2 + gamma * KL( N(mu, sigma^2) || Enc(z | W) )

where W are the weight tokens of a checkpoint and Enc(z | W) is its Stage 1 posterior.
At inference, z ~ N(mu, sigma^2) is decoded into weight tokens.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


__all__ = ["Projector", "gaussian_kl"]


class Projector(nn.Module):
    """MLP that maps a prompt embedding to (mu, log_var) of a latent Gaussian."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        d_hidden: int = 4096,
        n_hidden: int = 2,
    ):
        super().__init__()
        layers = [nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.GELU()]
        for _ in range(n_hidden):
            layers += [nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden), nn.GELU()]
        self.trunk = nn.Sequential(*layers)
        self.mu_head = nn.Linear(d_hidden, d_out)
        self.log_var_head = nn.Linear(d_hidden, d_out)
        self.d_in, self.d_out, self.d_hidden = d_in, d_out, d_hidden

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.mu_head(h), self.log_var_head(h).clamp(-10.0, 10.0)

    @staticmethod
    def sample(mu: torch.Tensor, log_var: torch.Tensor, T: float = 1.0) -> torch.Tensor:
        """z = mu + T * sigma * eps. T = 0 returns mu."""
        if T == 0.0:
            return mu
        return mu + T * torch.exp(0.5 * log_var) * torch.randn_like(mu)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def gaussian_kl(mu_q: torch.Tensor, log_var_q: torch.Tensor,
                mu_p: torch.Tensor, log_var_p: torch.Tensor) -> torch.Tensor:
    """KL( N(mu_q, var_q) || N(mu_p, var_p) ) for diagonal Gaussians.

    Summed over the latent dimension and averaged over the batch, the same reduction
    as the Stage 1 KL term.
    """
    kl = 0.5 * (log_var_p - log_var_q
                + (log_var_q.exp() + (mu_q - mu_p).pow(2)) / log_var_p.exp()
                - 1.0)
    return kl.sum(dim=1).mean()
