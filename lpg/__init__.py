"""LPG — LLM-instructed Parameter Generation (TokenVAE + Projector).

Pipeline:
    state_dict ──filter──► raw_dict ──LearnableNormalizer──► normalised
        ──tokenize──► tokens ──TokenVAE──► z (latent)
                                            ▲
                                            │ Projector(text_emb)
                                            │
                                         prompt
"""
from .tokenize import (
    TokenLayout,
    filter_ckpt,
    tokenize_state_dict, detokenize_to_state_dict,
    make_validity_mask,
    positional_embedding_1d,
)
from .normalizer import LearnableNormalizer, is_positive_key
from .pe import TokenPE, MODULE_TYPES, TYPE2ID, classify_layout
from .token_vae import TokenVAE
from .projector import Projector
from .inference import encode_prompt, sample_state_dict, generate_state_dict

__all__ = [
    "TokenLayout",
    "filter_ckpt",
    "tokenize_state_dict", "detokenize_to_state_dict",
    "make_validity_mask",
    "positional_embedding_1d",
    "LearnableNormalizer", "is_positive_key",
    "TokenPE", "MODULE_TYPES", "TYPE2ID", "classify_layout",
    "TokenVAE", "Projector",
    "encode_prompt", "sample_state_dict", "generate_state_dict",
]
