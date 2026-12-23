"""LPG: LLM-instructed Parameter Generation.

Stage 1 trains a VAE over tokenized checkpoint weights. Stage 2 trains a projector that maps
the prompt embedding of a frozen LLM to a Gaussian in the VAE latent space. At inference a
latent is sampled from that Gaussian, decoded into weight tokens, and reassembled into a
state dict.
"""
from .tokenize import (
    TokenLayout,
    filter_ckpt,
    tokenize_state_dict, detokenize_to_state_dict,
    make_validity_mask,
    positional_embedding_1d,
)
from .normalizer import KeyNormalizer
from .pe import TokenPE, MODULE_TYPES, TYPE2ID, classify_layout
from .token_vae import TokenVAE
from .projector import Projector, gaussian_kl
from .inference import encode_prompts, sample_state_dict, generate_state_dict

__all__ = [
    "TokenLayout",
    "filter_ckpt",
    "tokenize_state_dict", "detokenize_to_state_dict",
    "make_validity_mask",
    "positional_embedding_1d",
    "KeyNormalizer",
    "TokenPE", "MODULE_TYPES", "TYPE2ID", "classify_layout",
    "TokenVAE", "Projector", "gaussian_kl",
    "encode_prompts", "sample_state_dict", "generate_state_dict",
]
