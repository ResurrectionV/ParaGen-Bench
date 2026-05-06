"""Per-token positional + structural embedding.

Three components, concatenated along the last dim:
    (A) layer-index sin/cos       — where in the architecture
    (B) in-layer position sin/cos — where within the layer
    (C) module-type embedding (learnable) — what role this token plays
        (weight / bias / bn_gamma / bn_beta / running_mean / running_var / other)

Output shape: `[seq_len, d_pe]` where d_pe = d_layer + d_pos + d_type.
Optionally up-projected to `dim_per_token` so it can be summed onto the tokens.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .tokenize import TokenLayout, positional_embedding_1d


__all__ = ["TokenPE", "MODULE_TYPES", "TYPE2ID", "classify_layout"]


MODULE_TYPES: Tuple[str, ...] = (
    "weight", "bias", "bn_gamma", "bn_beta",
    "running_mean", "running_var", "other",
)
TYPE2ID: Dict[str, int] = {m: i for i, m in enumerate(MODULE_TYPES)}
NUM_MODULE_TYPES = len(MODULE_TYPES)


def _classify(key: str) -> str:
    k = key.lower()
    if "running_var" in k: return "running_var"
    if "running_mean" in k: return "running_mean"
    is_bn_or_ln = ("bn" in k) or ("norm" in k) or ("layernorm" in k) or ("batchnorm" in k)
    is_bias = k.endswith(".bias") or k == "bias"
    is_weight = k.endswith(".weight") or k == "weight"
    if is_bn_or_ln and is_weight: return "bn_gamma"
    if is_bn_or_ln and is_bias:   return "bn_beta"
    if is_weight: return "weight"
    if is_bias: return "bias"
    return "other"


def classify_layout(layout: TokenLayout) -> List[str]:
    return [_classify(k) for k in layout.keys]


class TokenPE(nn.Module):
    """Compute the [seq_len, d_pe] PE for a fixed token layout.

    Args:
        layout       : TokenLayout from `tokenize_state_dict(...)`
        d_layer/d_pos: even sin/cos dims for layer-index and in-layer position
        d_type       : learnable module-type embedding dim
        project_to   : if set, output is up-projected to this dim with a Linear
                       so it can be summed onto tokens of shape `[B, project_to, S]`
    """

    def __init__(
        self,
        layout: TokenLayout,
        d_layer: int = 32,
        d_pos: int = 32,
        d_type: int = 32,
        project_to: Optional[int] = None,
    ):
        super().__init__()
        if d_layer % 2 or d_pos % 2:
            raise ValueError("d_layer / d_pos must be even (sin/cos pairs)")

        self.layout = layout
        self.d_layer, self.d_pos, self.d_type = d_layer, d_pos, d_type
        self.d_pe = d_layer + d_pos + d_type

        n_layers = max(len(layout.keys), 1)
        layer_pe_table = positional_embedding_1d(n_layers, d_layer)
        max_pos = max(layout.n_tokens_per_layer) if layout.n_tokens_per_layer else 1
        pos_pe_table = positional_embedding_1d(max(max_pos, 1), d_pos)

        token_layer_ids: List[int] = []
        token_pos_ids: List[int] = []
        token_type_ids: List[int] = []
        for li, (n_tok, type_label) in enumerate(zip(layout.n_tokens_per_layer,
                                                      classify_layout(layout))):
            tid = TYPE2ID.get(type_label, TYPE2ID["other"])
            for j in range(n_tok):
                token_layer_ids.append(li)
                token_pos_ids.append(j)
                token_type_ids.append(tid)

        self.register_buffer("layer_pe_table", layer_pe_table, persistent=False)
        self.register_buffer("pos_pe_table",   pos_pe_table,   persistent=False)
        self.register_buffer("token_layer_ids",
                             torch.tensor(token_layer_ids, dtype=torch.long), persistent=False)
        self.register_buffer("token_pos_ids",
                             torch.tensor(token_pos_ids,   dtype=torch.long), persistent=False)
        self.register_buffer("token_type_ids",
                             torch.tensor(token_type_ids,  dtype=torch.long), persistent=False)

        self.type_embedding = nn.Embedding(NUM_MODULE_TYPES, d_type)
        nn.init.normal_(self.type_embedding.weight, std=0.02)

        self.project_to = project_to
        if project_to is not None:
            self.up = nn.Linear(self.d_pe, project_to, bias=False)
            nn.init.normal_(self.up.weight, std=0.02)
        else:
            self.up = None

    @property
    def seq_len(self) -> int:
        return int(self.token_layer_ids.numel())

    def forward(self) -> torch.Tensor:
        layer = self.layer_pe_table[self.token_layer_ids]
        pos   = self.pos_pe_table[self.token_pos_ids]
        typ   = self.type_embedding(self.token_type_ids)
        pe    = torch.cat([layer, pos, typ], dim=-1)
        return self.up(pe) if self.up is not None else pe

    def inject_sum(self, tokens: torch.Tensor) -> torch.Tensor:
        """Add PE onto tokens shaped [B, dim_per_token, seq_len] (conv-1d convention)
        or [B, seq_len, dim_per_token] (transformer convention)."""
        if self.up is None:
            raise RuntimeError("inject_sum requires project_to=dim_per_token")
        pe = self.forward()
        if tokens.dim() != 3:
            raise ValueError(f"tokens must be 3D, got {tuple(tokens.shape)}")
        S, D = pe.shape
        if tokens.shape[-1] == S and tokens.shape[1] == D:
            return tokens + pe.t().unsqueeze(0)
        if tokens.shape[1] == S and tokens.shape[-1] == D:
            return tokens + pe.unsqueeze(0)
        raise ValueError(f"shape mismatch: tokens={tuple(tokens.shape)}, pe=[{S},{D}]")
