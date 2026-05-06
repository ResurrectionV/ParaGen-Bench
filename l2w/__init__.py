"""l2w — text-to-weights via TokenVAE + Projector.

Pipeline:
    state_dict ──tokenize──► tokens ──TokenVAE──► z (latent)
                                                   ▲
                                                   │ Projector(text_emb)
                                                   │
                                              prompt
"""
from .tokenize import (
    ParamStat, TokenLayout,
    filter_ckpt, compute_stats, normalize_ckpt, denormalize_ckpt,
    tokenize_state_dict, detokenize_to_state_dict,
    positional_embedding_1d,
)
from .pe import TokenPE, MODULE_TYPES, TYPE2ID, classify_layout
from .token_vae import TokenVAE
from .projector import Projector
from .inference import encode_prompt, sample_state_dict, generate_state_dict

__all__ = [
    "ParamStat", "TokenLayout",
    "filter_ckpt", "compute_stats", "normalize_ckpt", "denormalize_ckpt",
    "tokenize_state_dict", "detokenize_to_state_dict",
    "positional_embedding_1d",
    "TokenPE", "MODULE_TYPES", "TYPE2ID", "classify_layout",
    "TokenVAE", "Projector",
    "encode_prompt", "sample_state_dict", "generate_state_dict",
]
