"""Inference: prompt to state dict.

With a projector, (mu, sigma) = projector(prompt embedding) and z ~ N(mu, sigma^2).
Without one, z ~ N(0, I). The latent is decoded into weight tokens, reassembled into
tensors, and denormalized with the stored per-key statistics.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch

from .tokenize import detokenize_to_state_dict
from .normalizer import KeyNormalizer
from .token_vae import TokenVAE
from .projector import Projector


__all__ = ["encode_prompts", "sample_state_dict", "generate_state_dict"]


DEFAULT_TEXT_ENCODER = "Qwen/Qwen3-VL-8B-Instruct"


@torch.no_grad()
def encode_prompts(prompts: List[str],
                   model_name: str = DEFAULT_TEXT_ENCODER,
                   device: str = "cuda") -> torch.Tensor:
    """Embed prompts with a frozen LLM: mean of the last-layer hidden states over tokens.

    Returns a float32 tensor [len(prompts), hidden] on CPU. The model is loaded once and
    released before returning.
    """
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model_name)
    is_vlm = hasattr(config, "vision_config")
    if is_vlm:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        processor = AutoProcessor.from_pretrained(model_name)
        model = AutoModelForImageTextToText.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, attn_implementation="eager")
    else:
        from transformers import AutoModel, AutoTokenizer
        processor = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
    model = model.to(device).eval()

    embs = []
    for prompt in prompts:
        if is_vlm:
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            text = processor.apply_chat_template(messages, tokenize=False,
                                                 add_generation_prompt=False)
            inputs = processor(text=[text], return_tensors="pt").to(device)
        else:
            inputs = processor([prompt], truncation=True, max_length=256,
                               return_tensors="pt").to(device)
        out = model(**inputs, output_hidden_states=True, return_dict=True)
        hidden = out.hidden_states[-1][0]                          # [tokens, hidden]
        mask = inputs["attention_mask"][0].bool()
        embs.append(hidden[mask].float().mean(0).cpu())

    del model, processor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.stack(embs, dim=0)


@torch.no_grad()
def sample_state_dict(
    vae: TokenVAE,
    normalizer: KeyNormalizer,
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
    norm_cpu = normalizer.to("cpu")
    raw_dict = norm_cpu.decode(norm_dict)
    return {k: v.detach() for k, v in raw_dict.items()}


@torch.no_grad()
def generate_state_dict(
    vae: TokenVAE,
    normalizer: KeyNormalizer,
    *,
    projector: Optional[Projector] = None,
    prompt: Optional[str] = None,
    text_encoder: str = DEFAULT_TEXT_ENCODER,
    seed: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Generate one state dict, conditioned on `prompt` if a projector is given."""
    if projector is not None and prompt is not None:
        device = vae.device
        text_emb = encode_prompts([prompt], model_name=text_encoder,
                                  device=str(device)).to(device)
        mu, log_var = projector(text_emb)
        if seed is not None:
            torch.manual_seed(seed)
        z = projector.sample(mu, log_var)
        return sample_state_dict(vae, normalizer, z=z)
    return sample_state_dict(vae, normalizer, seed=seed)
