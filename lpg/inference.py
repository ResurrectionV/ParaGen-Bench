"""Inference: text prompt → state_dict.

Two modes:
  1. Stage-1 only:    z ~ N(0, I)            → vae.decode(z) → state_dict
  2. Stage-1+Stage-2: z = projector(text_emb)→ vae.decode(z) → state_dict

Always uses a `LearnableNormalizer` to invert the per-key affine on the way out.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

from .tokenize import detokenize_to_state_dict
from .normalizer import LearnableNormalizer
from .token_vae import TokenVAE
from .projector import Projector


__all__ = ["encode_prompt", "sample_state_dict", "generate_state_dict"]


@torch.no_grad()
def encode_prompt(text: str,
                  model_name: str = "sentence-transformers/all-MiniLM-L12-v2",
                  device: str = "cuda") -> torch.Tensor:
    """Mean-pooled hidden state of `text` from a frozen sentence transformer."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32).to(device).eval()
    ids = tok([text], padding=True, truncation=True, max_length=128,
              return_tensors="pt").to(device)
    out = enc(**ids).last_hidden_state
    mask = ids["attention_mask"].unsqueeze(-1).float()
    pooled = ((out * mask).sum(1) / mask.sum(1).clamp(min=1))[0].cpu()
    del enc, tok
    return pooled


@torch.no_grad()
def sample_state_dict(
    vae: TokenVAE,
    normalizer: LearnableNormalizer,
    z: Optional[torch.Tensor] = None,
    seed: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Decode one state_dict from a latent (or from N(0,I) if z is None)."""
    device = vae.device
    if z is None:
        if seed is not None:
            torch.manual_seed(seed)
        z = torch.randn(1, vae.d_latent, device=device)
    if z.dim() == 1:
        z = z.unsqueeze(0)
    z = z.to(device)
    rec = vae.decode(z)                                        # [1, D, seq_len]
    rec_tokens = rec[0].t().contiguous().cpu()                 # [seq_len, D]
    norm_dict = detokenize_to_state_dict(rec_tokens, vae.layout)
    # bring normaliser to CPU for the inverse to keep memory low
    norm_cpu = normalizer.to("cpu")
    raw_dict = norm_cpu.decode(norm_dict)
    return {k: v.detach() for k, v in raw_dict.items()}


@torch.no_grad()
def generate_state_dict(
    vae: TokenVAE,
    normalizer: LearnableNormalizer,
    *,
    projector: Optional[Projector] = None,
    prompt: Optional[str] = None,
    text_encoder: str = "sentence-transformers/all-MiniLM-L12-v2",
    seed: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """End-to-end text → state_dict."""
    if projector is not None and prompt is not None:
        device = vae.device
        text_emb = encode_prompt(prompt, model_name=text_encoder,
                                 device=str(device)).to(device)
        z = projector(text_emb.unsqueeze(0))
        return sample_state_dict(vae, normalizer, z=z, seed=seed)
    return sample_state_dict(vae, normalizer, seed=seed)
