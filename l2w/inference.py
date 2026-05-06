"""Inference: text prompt → state_dict.

Two modes supported:
  1. Stage-1 only:    z ~ N(0, I)        → vae.decode(z) → state_dict
  2. Stage-1 + Stage-2: z = projector(text_emb) → vae.decode(z) → state_dict

Use `encode_prompt` to turn a prompt string into the text-encoder hidden vector
that the projector expects (default: sentence-transformers/all-MiniLM-L12-v2).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

from .tokenize import (
    detokenize_to_state_dict, denormalize_ckpt,
)
from .token_vae import TokenVAE
from .projector import Projector


__all__ = ["encode_prompt", "sample_state_dict", "generate_state_dict"]


# ---------------------------------------------------------------------------- #
@torch.no_grad()
def encode_prompt(text: str,
                  model_name: str = "sentence-transformers/all-MiniLM-L12-v2",
                  device: str = "cuda") -> torch.Tensor:
    """Mean-pooled hidden state of `text` from a frozen sentence transformer.
    Returns [d_emb] tensor on CPU (move to device as needed)."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32).to(device).eval()
    ids = tok([text], padding=True, truncation=True, max_length=128,
              return_tensors="pt").to(device)
    out = enc(**ids).last_hidden_state                      # [1, T, d]
    mask = ids["attention_mask"].unsqueeze(-1).float()
    pooled = ((out * mask).sum(1) / mask.sum(1).clamp(min=1))[0].cpu()
    del enc, tok
    return pooled


# ---------------------------------------------------------------------------- #
@torch.no_grad()
def sample_state_dict(
    vae: TokenVAE,
    stats: Dict,
    z: Optional[torch.Tensor] = None,
    seed: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Decode one state_dict from a latent vector (or from N(0,I) if z is None).

    Args:
        vae   : trained TokenVAE
        stats : compute_stats output (for denormalisation)
        z     : optional [d_latent] tensor (or [1, d_latent]); else sampled fresh
        seed  : RNG seed for the prior sample (only when z is None)
    Returns:
        {key: tensor} state_dict in original (denormalised) parameter space
    """
    device = vae.device
    if z is None:
        if seed is not None:
            torch.manual_seed(seed)
        z = torch.randn(1, vae.d_latent, device=device)
    if z.dim() == 1:
        z = z.unsqueeze(0)
    z = z.to(device)
    rec = vae.decode(z)                                     # [1, D, seq_len]
    rec_tokens = rec[0].t().contiguous().cpu()              # [seq_len, D]
    rec_norm = detokenize_to_state_dict(rec_tokens, vae.layout)
    return denormalize_ckpt(rec_norm, stats)


# ---------------------------------------------------------------------------- #
@torch.no_grad()
def generate_state_dict(
    vae: TokenVAE,
    stats: Dict,
    *,
    projector: Optional[Projector] = None,
    prompt: Optional[str] = None,
    text_encoder: str = "sentence-transformers/all-MiniLM-L12-v2",
    seed: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """End-to-end text → state_dict.

    Modes:
      - projector + prompt provided  →  z = projector(encode_prompt(prompt))
      - else                          →  z ~ N(0, I) (Stage-1 only)
    """
    if projector is not None and prompt is not None:
        device = vae.device
        text_emb = encode_prompt(prompt, model_name=text_encoder,
                                  device=str(device)).to(device)
        z = projector(text_emb.unsqueeze(0))                # [1, d_latent]
        return sample_state_dict(vae, stats, z=z, seed=seed)
    return sample_state_dict(vae, stats, seed=seed)
