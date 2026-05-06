"""state_dict ↔ token-sequence pipeline.

Workflow:

    state_dict
        │  filter_ckpt        (drop num_batches_tracked / non-float / excluded keys)
        ▼
    filtered_dict
        │  compute_stats      (per-key mean+std; running_var via log-pivot)
        │  normalize_ckpt
        ▼
    normalized_dict
        │  tokenize_state_dict (per-layer flatten + pad to dim_per_token; NaN pad)
        ▼
    tokens [seq_len, dim_per_token]   +   TokenLayout (metadata for inverse)

    inverse:
        tokens ──detokenize──► normalized_dict ──denormalize──► state_dict
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import math
import torch


__all__ = [
    "ParamStat", "TokenLayout",
    "filter_ckpt", "compute_stats",
    "normalize_ckpt", "denormalize_ckpt",
    "tokenize_state_dict", "detokenize_to_state_dict",
    "positional_embedding_1d",
]


# ============================================================================
# Stage 1: filter / normalize  (per-key)
# ============================================================================

def filter_ckpt(
    state_dict: Dict[str, torch.Tensor],
    exclude_keys: Tuple[str, ...] = (),
) -> Dict[str, torch.Tensor]:
    """Drop keys that should not enter the generator:
        - any key in `exclude_keys` (e.g. huge embedding tables you decide to freeze)
        - num_batches_tracked (BN integer bookkeeping)
        - non-float / non-tensor values
    Returns a fresh dict on CPU in float32.
    """
    excl = set(exclude_keys)
    out: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k in excl: continue
        if "num_batches_tracked" in k: continue
        if not torch.is_tensor(v): continue
        if not torch.is_floating_point(v): continue
        out[k] = v.detach().to(torch.float32).cpu()
    return out


@dataclass
class ParamStat:
    shape: Tuple[int, ...]
    mean: float
    std: float
    pre_mean: Optional[float] = None      # only for running_var (log-space pivot)


def compute_stats(filtered_ckpts: List[Dict[str, torch.Tensor]]) -> Dict[str, ParamStat]:
    """Per-key mean/std across a list of filtered ckpts.

    `running_var` keys are first transformed to log space:
        log_x = log(x / pre_mean + 0.05),   pre_mean = 0.95 * mean(x)
    so the generator regresses on a near-Gaussian rather than a half-bounded scale.
    """
    if not filtered_ckpts:
        raise ValueError("empty filtered_ckpts")
    keys = list(filtered_ckpts[0].keys())
    for c in filtered_ckpts[1:]:
        if list(c.keys()) != keys:
            raise ValueError("ckpt keys differ across the pool")

    stats: Dict[str, ParamStat] = {}
    for key in keys:
        shape = tuple(filtered_ckpts[0][key].shape)
        is_var = "running_var" in key
        means, stds, pre_means = [], [], []
        for c in filtered_ckpts:
            t = c[key]
            if is_var:
                pm = float((t.mean() * 0.95).item())
                tt = torch.log(t / max(pm, 1e-8) + 0.05)
                pre_means.append(pm)
                means.append(float(tt.mean().item()))
                stds.append(max(float(tt.std(unbiased=False).item()), 1e-8))
            else:
                means.append(float(t.mean().item()))
                stds.append(max(float(t.std(unbiased=False).item()), 1e-8))
        stats[key] = ParamStat(
            shape=shape,
            mean=sum(means) / len(means),
            std=max(sum(stds) / len(stds), 1e-8),
            pre_mean=(sum(pre_means) / len(pre_means)) if is_var else None,
        )
    return stats


def normalize_ckpt(
    filtered: Dict[str, torch.Tensor],
    stats: Dict[str, ParamStat],
) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, t in filtered.items():
        st = stats[k]
        if st.pre_mean is not None:                              # running_var → log
            t = torch.log(t / max(st.pre_mean, 1e-8) + 0.05)
        out[k] = (t - st.mean) / st.std
    return out


def denormalize_ckpt(
    normalized: Dict[str, torch.Tensor],
    stats: Dict[str, ParamStat],
) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, t in normalized.items():
        st = stats[k]
        t = t * st.std + st.mean
        if st.pre_mean is not None:
            t = torch.clamp(torch.exp(t) - 0.05, min=1e-3) * st.pre_mean
        out[k] = t
    return out


# ============================================================================
# Stage 2: tokenisation  (per-layer flatten + pad to dim_per_token)
# ============================================================================

@dataclass
class TokenLayout:
    keys: List[str] = field(default_factory=list)
    shapes: List[Tuple[int, ...]] = field(default_factory=list)
    numel: List[int] = field(default_factory=list)               # real (non-pad) elements per layer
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
    fill_value: float = float("nan"),
) -> Tuple[torch.Tensor, TokenLayout]:
    """Per-layer flatten + pad each layer to a multiple of dim_per_token; concat.

    Padding cells hold `fill_value` (NaN by default). Loss code can use
    `nan_to_num(0.0)` for the encoder input and `~isnan` as a mask for the recon
    loss.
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
            pad = torch.full((n_pad,), fill_value, dtype=flat.dtype, device=flat.device)
            flat = torch.cat([flat, pad], dim=0)
        n_token = flat.numel() // dim_per_token
        chunks.append(flat.view(n_token, dim_per_token))
        layout.keys.append(key)
        layout.shapes.append(tuple(t.shape))
        layout.numel.append(n)
        layout.n_tokens_per_layer.append(n_token)
    return torch.cat(chunks, dim=0), layout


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
        flat = layer_tokens.flatten()[:n]                        # drop pad
        out[key] = flat.view(*shape).contiguous()
        cursor += n_token
    return out


# ============================================================================
# Stage 3: positional embedding (sin/cos 1D — for global token position)
# ============================================================================

def positional_embedding_1d(seq_len: int, d_model: int) -> torch.Tensor:
    """Standard NLP-style sin/cos PE → [seq_len, d_model]."""
    if d_model % 2 != 0:
        raise ValueError(f"d_model must be even, got {d_model}")
    pe = torch.zeros(seq_len, d_model)
    pos = torch.arange(0, seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) *
                    (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe
