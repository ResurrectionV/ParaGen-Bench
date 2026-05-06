"""state_dict ↔ token-sequence pipeline (l2w-flavour).

Pipeline:

    state_dict
        │  filter_ckpt           (drop num_batches_tracked / non-float / excluded keys)
        ▼
    filtered_dict
        │  LearnableNormalizer.encode    (per-key learnable affine; running_var via softplus⁻¹)
        ▼
    normalized_dict
        │  tokenize_state_dict   (per-layer flatten, zero-pad to dim_per_token; emit length mask)
        ▼
    tokens [seq_len, dim_per_token]   +   TokenLayout   +   ValidityMask

    inverse:
        tokens ──detokenize──► normalized_dict ──LearnableNormalizer.decode──► state_dict

Differences from prior parameter-generation pipelines (pdiff / RPG):
    * positive-only keys (running_var) use **softplus⁻¹** instead of log-pivot
      with magic constants (`log(x/0.95·mean + 0.05)`)
    * pad cells are filled with **zero**, not NaN; a `validity_mask` records
      where the real elements live, used to mask the recon loss
    * the affine `(x - β) / γ` per-key normalisation is **learnable** —
      initialised from offline (mean, std) but jointly optimised with the VAE
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import math
import torch


__all__ = [
    "TokenLayout",
    "filter_ckpt",
    "tokenize_state_dict", "detokenize_to_state_dict",
    "make_validity_mask",
    "positional_embedding_1d",
]


# ============================================================================
# 1.  Filtering: drop bookkeeping / non-float keys
# ============================================================================

def filter_ckpt(
    state_dict: Dict[str, torch.Tensor],
    exclude_keys: Tuple[str, ...] = (),
) -> Dict[str, torch.Tensor]:
    """Drop keys not entering the generator. Returns a fresh CPU/float32 dict."""
    excl = set(exclude_keys)
    out: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k in excl: continue
        if "num_batches_tracked" in k: continue
        if not torch.is_tensor(v): continue
        if not torch.is_floating_point(v): continue
        out[k] = v.detach().to(torch.float32).cpu()
    return out


# ============================================================================
# 2.  Tokenisation: per-layer flatten + ZERO-pad to dim_per_token
# ============================================================================

@dataclass
class TokenLayout:
    keys: List[str] = field(default_factory=list)
    shapes: List[Tuple[int, ...]] = field(default_factory=list)
    numel: List[int] = field(default_factory=list)
    n_tokens_per_layer: List[int] = field(default_factory=list)
    dim_per_token: int = 0

    @property
    def seq_len(self) -> int:
        return sum(self.n_tokens_per_layer)

    @property
    def total_real_elements(self) -> int:
        return sum(self.numel)


def tokenize_state_dict(
    normalized: Dict[str, torch.Tensor],
    dim_per_token: int,
) -> Tuple[torch.Tensor, TokenLayout]:
    """Per-layer flatten, ZERO-pad each layer to a multiple of dim_per_token.

    Pad cells are 0 (no NaN). Use `make_validity_mask(layout)` to get the
    [seq_len, dim_per_token] 0/1 mask of real cells for masking the recon loss.
    """
    if dim_per_token <= 0:
        raise ValueError(f"dim_per_token must be positive, got {dim_per_token}")
    layout = TokenLayout(dim_per_token=dim_per_token)
    chunks: List[torch.Tensor] = []
    for key, t in normalized.items():
        flat = t.flatten()
        n = flat.numel()
        n_pad = (-n) % dim_per_token
        if n_pad > 0:
            pad = torch.zeros(n_pad, dtype=flat.dtype, device=flat.device)
            flat = torch.cat([flat, pad], dim=0)
        n_token = flat.numel() // dim_per_token
        chunks.append(flat.view(n_token, dim_per_token))
        layout.keys.append(key)
        layout.shapes.append(tuple(t.shape))
        layout.numel.append(n)
        layout.n_tokens_per_layer.append(n_token)
    return torch.cat(chunks, dim=0), layout


def make_validity_mask(layout: TokenLayout) -> torch.Tensor:
    """[seq_len, dim_per_token] mask: 1 = real, 0 = pad. Cached on the layout."""
    mask = torch.zeros(layout.seq_len, layout.dim_per_token)
    cursor = 0
    D = layout.dim_per_token
    for n_token, n_real in zip(layout.n_tokens_per_layer, layout.numel):
        full = n_real // D
        partial = n_real % D
        if full > 0:
            mask[cursor: cursor + full, :] = 1.0
        if partial > 0:
            mask[cursor + full, :partial] = 1.0
        cursor += n_token
    return mask


def detokenize_to_state_dict(
    tokens: torch.Tensor,
    layout: TokenLayout,
) -> Dict[str, torch.Tensor]:
    if tokens.dim() == 3:
        if tokens.shape[0] != 1:
            raise ValueError(f"detokenize expects single ckpt, got batch={tokens.shape[0]}")
        tokens = tokens.squeeze(0)
    if tokens.dim() != 2:
        raise ValueError(f"expected [seq_len, D], got {tuple(tokens.shape)}")
    if tokens.shape[1] != layout.dim_per_token:
        raise ValueError(f"D mismatch: tokens={tokens.shape[1]} layout={layout.dim_per_token}")
    if tokens.shape[0] != layout.seq_len:
        raise ValueError(f"seq_len mismatch: tokens={tokens.shape[0]} layout={layout.seq_len}")

    out: Dict[str, torch.Tensor] = {}
    cursor = 0
    for key, shape, n, n_token in zip(layout.keys, layout.shapes, layout.numel,
                                      layout.n_tokens_per_layer):
        layer_tokens = tokens[cursor: cursor + n_token]
        flat = layer_tokens.flatten()[:n]
        out[key] = flat.view(*shape).contiguous()
        cursor += n_token
    return out


# ============================================================================
# 3.  Positional embedding (sin/cos 1D)
# ============================================================================

def positional_embedding_1d(seq_len: int, d_model: int) -> torch.Tensor:
    if d_model % 2 != 0:
        raise ValueError(f"d_model must be even, got {d_model}")
    pe = torch.zeros(seq_len, d_model)
    pos = torch.arange(0, seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) *
                    (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe
