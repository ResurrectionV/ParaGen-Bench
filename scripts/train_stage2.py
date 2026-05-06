"""Stage-2: train Projector(prompt_emb → μ).

Uses the LearnableNormalizer + VAE saved by Stage-1.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from _common import REPO_ROOT, load_example, load_ckpt_state_dict
sys.path.insert(0, str(REPO_ROOT))
from l2w import (
    filter_ckpt, LearnableNormalizer,
    tokenize_state_dict, TokenVAE, Projector, encode_prompt,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", required=True)
    ap.add_argument("--vae_ckpt", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--text_encoder", default="sentence-transformers/all-MiniLM-L12-v2")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--d_hidden", type=int, default=4096)
    ap.add_argument("--n_hidden", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    task = load_example(args.example)

    # 1) load Stage-1 VAE + normaliser
    bundle = torch.load(args.vae_ckpt, map_location="cpu", weights_only=False)
    sa = bundle["args"]; layout = bundle["layout"]
    vae = TokenVAE(
        layout=layout, dim_per_token=sa["dim_per_token"],
        channels=tuple(sa["vae_channels"]), d_latent=sa["d_latent"],
        kernel_size=sa.get("kernel_size", 7),
        pe_d_layer=sa.get("pe_d_layer", 32),
        pe_d_pos=sa.get("pe_d_pos", 32),
        pe_d_type=sa.get("pe_d_type", 32),
    ).to(device).eval()
    vae.load_state_dict(bundle["vae"])
    for p in vae.parameters():
        p.requires_grad_(False)

    normalizer = LearnableNormalizer(keys=layout.keys).to(device).eval()
    normalizer.load_state_dict(bundle["normalizer"])
    for p in normalizer.parameters():
        p.requires_grad_(False)
    print(f"==> loaded VAE + normaliser from {args.vae_ckpt}  d_latent={vae.d_latent}")

    # 2) target μs from collect ckpts
    ckpt_paths = sorted(Path(task.CKPT_DIR).glob("*.pth"))
    print(f"==> encoding {len(ckpt_paths)} collect ckpts → target μs ..")
    target_mus = []
    with torch.no_grad():
        for p in ckpt_paths:
            sd = load_ckpt_state_dict(p)
            fl = filter_ckpt(sd, exclude_keys=getattr(task, "EXCLUDE_KEYS", ()))
            normed = normalizer.encode({k: v.to(device) for k, v in fl.items()})
            normed_cpu = {k: v.detach().cpu() for k, v in normed.items()}
            tokens, _ = tokenize_state_dict(normed_cpu, dim_per_token=sa["dim_per_token"])
            x = tokens.t().unsqueeze(0).to(device)
            mu, _ = vae.encode(x)
            target_mus.append(mu[0].cpu())
    target_mus = torch.stack(target_mus, dim=0).to(device)
    print(f"    target μ stats: mean={target_mus.mean().item():+.3f} "
          f"std={target_mus.std().item():.3f}")

    # 3) prompt embedding
    print(f"==> encoding prompt via {args.text_encoder}")
    prompt_emb = encode_prompt(task.PROMPT, model_name=args.text_encoder, device=str(device))
    d_in = prompt_emb.size(-1)
    prompt_emb = prompt_emb.unsqueeze(0).to(device)
    print(f"    prompt emb dim={d_in}")

    proj = Projector(d_in=d_in, d_out=vae.d_latent,
                     d_hidden=args.d_hidden, n_hidden=args.n_hidden).to(device)
    print(f"==> Projector params: {proj.num_params()/1e6:.2f}M")
    opt = torch.optim.AdamW(proj.parameters(), lr=args.lr,
                             weight_decay=args.weight_decay)

    target_mean = target_mus.mean(dim=0, keepdim=True)
    history = []
    pbar = tqdm(range(1, args.epochs + 1), desc="epoch", unit="ep")
    for epoch in pbar:
        proj.train()
        opt.zero_grad(set_to_none=True)
        mu_pred = proj(prompt_emb)
        loss = F.mse_loss(mu_pred, target_mean)
        loss.backward()
        opt.step()
        history.append({"epoch": epoch, "mse": loss.item()})
        pbar.set_postfix(mse=f"{loss.item():.5f}")
    pbar.close()

    torch.save({"projector": proj.state_dict(),
                "args": vars(args),
                "d_in": d_in, "d_out": vae.d_latent,
                "text_encoder": args.text_encoder,
                "prompt": task.PROMPT,
                "example": task.NAME,
                "vae_ckpt": str(args.vae_ckpt)},
               args.out_dir / "projector.pt")
    with open(args.out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"==> done. → {args.out_dir}/projector.pt  final MSE={history[-1]['mse']:.5f}")


if __name__ == "__main__":
    main()
