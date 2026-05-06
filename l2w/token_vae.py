"""Stage-1: TokenVAE — 1D-conv encoder/decoder over tokens [B, D, L].

    tokens [B, D, L]  (zero-padded; companion `validity_mask` marks real cells)
        + structural PE (TokenPE.inject_sum on real tokens)
        ▼
    Encoder: stride-2 Conv1d stack          length L → L/2^depth
        ▼
    flatten → Linear → (μ, logσ²) ∈ R^{B × d_latent}
        │  reparam:  z = μ + T·exp(0.5·log_var)·ε        (standard VAE)
        ▼
    Decoder: ConvTranspose1d stack mirroring encoder    length L/2^depth → L
        ▼
    rec [B, D, L]

Loss:
    recon_loss = mean over (validity_mask==1) cells of (rec - tokens)^2
    kld_loss   = KL( N(μ, σ²) || N(0, I) )
    total      = recon_loss + kld_weight · kld_loss

The validity mask replaces the NaN-pad / `nan_to_num` trick used in pdiff/RPG;
it is strictly equivalent (pad cells contribute zero to the loss) but keeps
all tensors in normal float space.

We use the standard VAE reparameterisation (μ + exp(0.5·log_var)·ε) — no
fixed-noise / `manual_std` trick. Stochasticity is governed by the learned
log_var head and an optional sampling-time temperature `T`.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenize import TokenLayout
from .pe import TokenPE


__all__ = ["TokenVAE"]


def _round_up(n: int, m: int) -> int:
    return ((n + m - 1) // m) * m


def _norm(c: int) -> nn.Module:
    """GroupNorm — independent of batch size, stable at bs=1."""
    g = min(8, c)
    while c % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, c)


class TokenVAE(nn.Module):
    def __init__(
        self,
        layout: TokenLayout,
        dim_per_token: int,
        channels: List[int] = (64, 128, 256, 256),
        d_latent: int = 256,
        kernel_size: int = 7,
        pe_d_layer: int = 32,
        pe_d_pos: int = 32,
        pe_d_type: int = 32,
    ):
        super().__init__()
        if dim_per_token != layout.dim_per_token:
            raise ValueError(f"dim_per_token mismatch: arg={dim_per_token} layout={layout.dim_per_token}")
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")

        channels = list(channels)
        depth = len(channels)
        seq_len = layout.seq_len
        seq_len_padded = _round_up(seq_len, 2 ** depth)
        last_length = seq_len_padded // (2 ** depth)

        self.layout = layout
        self.dim_per_token = dim_per_token
        self.d_latent = d_latent
        self.channels = channels
        self.seq_len = seq_len
        self.seq_len_padded = seq_len_padded
        self.last_length = last_length
        self.last_channel = channels[-1]
        self.kernel_size = kernel_size

        # structural PE — sum-injected onto tokens (project to dim_per_token)
        self.pe = TokenPE(layout, d_layer=pe_d_layer, d_pos=pe_d_pos,
                          d_type=pe_d_type, project_to=dim_per_token)

        # encoder
        enc: List[nn.Module] = []
        in_dim = dim_per_token
        for c in channels:
            enc += [
                nn.Conv1d(in_dim, c, kernel_size, stride=2, padding=kernel_size // 2),
                _norm(c),
                nn.LeakyReLU(inplace=True),
            ]
            in_dim = c
        self.encoder = nn.Sequential(*enc)

        # latent head
        self.to_latent = nn.Linear(channels[-1] * last_length, d_latent)
        self.fc_mu  = nn.Linear(d_latent, d_latent)
        self.fc_var = nn.Linear(d_latent, d_latent)

        # decoder
        self.from_latent = nn.Linear(d_latent, channels[-1] * last_length)
        rev = list(reversed(channels))
        dec: List[nn.Module] = []
        for i in range(len(rev) - 1):
            dec += [
                nn.ConvTranspose1d(rev[i], rev[i + 1], kernel_size,
                                   stride=2, padding=kernel_size // 2, output_padding=1),
                _norm(rev[i + 1]),
                nn.ELU(inplace=True),
            ]
        self.decoder = nn.Sequential(*dec)
        self.final_layer = nn.Sequential(
            nn.ConvTranspose1d(rev[-1], rev[-1], kernel_size,
                               stride=2, padding=kernel_size // 2, output_padding=1),
            nn.BatchNorm1d(rev[-1]),
            nn.ELU(inplace=True),
            nn.Conv1d(rev[-1], dim_per_token, kernel_size, stride=1, padding=kernel_size // 2),
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def num_params(self) -> Dict[str, int]:
        n = lambda p: sum(x.numel() for x in p)
        return {
            "pe":      n(self.pe.parameters()),
            "encoder": n(self.encoder.parameters()) + n(self.to_latent.parameters())
                     + n(self.fc_mu.parameters())  + n(self.fc_var.parameters()),
            "decoder": n(self.from_latent.parameters()) + n(self.decoder.parameters())
                     + n(self.final_layer.parameters()),
            "total":   n(self.parameters()),
        }

    # ------------------------------------------------------------------ #
    def _pad_seq(self, tokens: torch.Tensor) -> torch.Tensor:
        """Right-pad along sequence dim with zeros to a multiple of 2^depth."""
        if tokens.shape[-1] == self.seq_len_padded:
            return tokens
        if tokens.shape[-1] != self.seq_len:
            raise ValueError(f"expected last dim {self.seq_len} or {self.seq_len_padded}, "
                             f"got {tokens.shape[-1]}")
        pad_len = self.seq_len_padded - self.seq_len
        pad = torch.zeros((tokens.shape[0], tokens.shape[1], pad_len),
                          dtype=tokens.dtype, device=tokens.device)
        return torch.cat([tokens, pad], dim=-1)

    def _crop_seq(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., : self.seq_len]

    # ------------------------------------------------------------------ #
    def encode(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """tokens: [B, D, seq_len] (zero-padded; mask is the caller's job) → (μ, log_var)."""
        x = self._pad_seq(tokens)
        pe = self.pe()                           # [seq_len, D]
        x = x.clone()
        x[..., : self.seq_len] = x[..., : self.seq_len] + pe.t().unsqueeze(0)
        h = self.encoder(x).flatten(start_dim=1)
        h = self.to_latent(h)
        mu = self.fc_mu(h)
        log_var = self.fc_var(h).clamp(-10.0, 10.0)
        return mu, log_var

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z [B, d_latent] → tokens [B, D, seq_len]."""
        h = self.from_latent(z).view(-1, self.last_channel, self.last_length)
        h = self.decoder(h)
        return self._crop_seq(self.final_layer(h))

    @staticmethod
    def reparameterize(mu, log_var, T: float = 1.0) -> torch.Tensor:
        """Standard VAE reparam: z = μ + T · exp(0.5·log_var) · ε.
        T=0 returns μ (deterministic decode)."""
        if T == 0.0:
            return mu
        std = torch.exp(0.5 * log_var) * T
        return mu + std * torch.randn_like(std)

    # ------------------------------------------------------------------ #
    def forward(
        self,
        tokens: torch.Tensor,
        validity_mask: Optional[torch.Tensor] = None,
        T: float = 1.0,
        kld_weight: float = 0.05,
    ) -> Dict[str, torch.Tensor]:
        """Full forward + masked recon + KLD.

        Args:
            tokens        : [B, D, seq_len] zero-padded (no NaN)
            validity_mask : [seq_len, D] or [B, seq_len, D] 0/1 mask of real
                            (non-pad) cells. If None, every cell counts.
        """
        mu, log_var = self.encode(tokens)
        z = self.reparameterize(mu, log_var, T=T)
        rec = self.decode(z)

        diff = rec - tokens
        if validity_mask is None:
            recon_loss = diff.pow(2).mean()
        else:
            # bring mask to [B, D, seq_len] (matching tokens layout)
            m = validity_mask
            if m.dim() == 2:
                m = m.t().unsqueeze(0).expand_as(diff)            # [seq_len,D]→[1,D,S]
            elif m.dim() == 3 and m.shape[-1] == self.dim_per_token:
                m = m.transpose(1, 2)                              # [B,S,D]→[B,D,S]
            n_valid = m.sum().clamp(min=1)
            recon_loss = (diff.pow(2) * m).sum() / n_valid

        kld_loss = -0.5 * torch.mean(torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1))
        total = recon_loss + kld_weight * kld_loss
        return {"rec": rec, "mu": mu, "log_var": log_var, "z": z,
                "recon_loss": recon_loss, "kld_loss": kld_loss, "total_loss": total}
