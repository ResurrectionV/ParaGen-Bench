"""Stage 2: train the projector that maps a prompt embedding to a latent Gaussian.

The Stage 1 VAE and normalizer are frozen. For each checkpoint with weight tokens W and
Stage 1 posterior Enc(z | W), a training prompt is sampled and the projector predicts
(mu, sigma). The loss is

    L_proj = || W - Dec(mu) ||^2 + gamma * KL( N(mu, sigma^2) || Enc(z | W) )

Usage:
    python scripts/train_stage2.py --example cifar10_mobilenetv3 \
        --vae_ckpt runs/cifar10_mobilenetv3/stage1/vae_last.pt \
        --out_dir  runs/cifar10_mobilenetv3/stage2
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from tqdm.auto import tqdm

from _common import REPO_ROOT, load_example, load_ckpt_state_dict
sys.path.insert(0, str(REPO_ROOT))
from lpg.inference import DEFAULT_TEXT_ENCODER
from lpg import (
    filter_ckpt, KeyNormalizer,
    tokenize_state_dict, make_validity_mask, TokenVAE,
    Projector, gaussian_kl, encode_prompts,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", required=True)
    ap.add_argument("--vae_ckpt", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--text_encoder", default=DEFAULT_TEXT_ENCODER,
                    help="frozen LLM that embeds the prompts")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--gamma", type=float, default=0.05,
                    help="weight of the KL term to the Stage 1 posterior")
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--d_hidden", type=int, default=4096)
    ap.add_argument("--n_hidden", type=int, default=2)
    ap.add_argument("--print_every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    task = load_example(args.example)

    # Stage 1 VAE and normalizer, frozen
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

    normalizer = KeyNormalizer(keys=layout.keys).to(device).eval()
    normalizer.load_state_dict(bundle["normalizer"])
    validity_mask = make_validity_mask(layout).to(device)
    noise_std = sa.get("noise_std")
    if noise_std is not None and noise_std < 0:
        noise_std = None
    print(f"loaded VAE and normalizer from {args.vae_ckpt}  d_latent={vae.d_latent}")

    # weight tokens W and Stage 1 posterior Enc(z | W) of every checkpoint
    ckpt_paths = sorted(Path(task.CKPT_DIR).glob("*.pth"))
    if not ckpt_paths:
        raise FileNotFoundError(f"no ckpts under {task.CKPT_DIR}")
    print(f"encoding {len(ckpt_paths)} checkpoints")
    tokens, post_mu, post_log_var = [], [], []
    with torch.no_grad():
        for p in ckpt_paths:
            sd = load_ckpt_state_dict(p)
            fl = filter_ckpt(sd, exclude_keys=getattr(task, "EXCLUDE_KEYS", ()))
            normed = normalizer.encode({k: v.to(device) for k, v in fl.items()})
            normed_cpu = {k: v.detach().cpu() for k, v in normed.items()}
            tok, _ = tokenize_state_dict(normed_cpu, dim_per_token=sa["dim_per_token"])
            x = tok.t().contiguous()                              # [D, seq_len]
            mu, log_var = vae.encode(x.unsqueeze(0).to(device))
            if noise_std is not None:
                # Stage 1 sampled z ~ N(mu, noise_std^2), so that is the posterior
                log_var = torch.full_like(log_var, 2.0 * math.log(max(noise_std, 1e-6)))
            tokens.append(x)
            post_mu.append(mu[0].cpu()); post_log_var.append(log_var[0].cpu())
    tokens = torch.stack(tokens, dim=0)                           # [N, D, seq_len], CPU
    post_mu = torch.stack(post_mu, dim=0).to(device)
    post_log_var = torch.stack(post_log_var, dim=0).to(device)
    n_ckpt = tokens.shape[0]

    # embeddings of the training prompts
    prompts = list(task.TRAIN_PROMPTS)
    print(f"encoding {len(prompts)} training prompts with {args.text_encoder}")
    prompt_embs = encode_prompts(prompts, model_name=args.text_encoder,
                                 device=str(device)).to(device)
    d_in = prompt_embs.size(-1)

    proj = Projector(d_in=d_in, d_out=vae.d_latent,
                     d_hidden=args.d_hidden, n_hidden=args.n_hidden).to(device)
    print(f"Projector params: {proj.num_params()/1e6:.2f}M")
    opt = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    history = []
    pbar = tqdm(range(1, args.epochs + 1), desc="epoch", unit="ep")
    for epoch in pbar:
        proj.train()
        perm = torch.randperm(n_ckpt)
        ep_r, ep_k, n_b = 0.0, 0.0, 0
        for s in range(0, n_ckpt, args.batch_size):
            idx = perm[s: s + args.batch_size]
            w = tokens[idx].to(device, non_blocking=True)
            # each checkpoint is paired with a randomly sampled training prompt
            h = prompt_embs[torch.randint(0, len(prompts), (len(idx),), device=device)]
            mu, log_var = proj(h)
            recon = vae.recon_loss(vae.decode(mu), w, validity_mask)
            idx_d = idx.to(device)
            kl = gaussian_kl(mu, log_var, post_mu[idx_d], post_log_var[idx_d])
            loss = recon + args.gamma * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(proj.parameters(), args.grad_clip)
            opt.step()
            ep_r += recon.item(); ep_k += kl.item(); n_b += 1
        sched.step()
        r_avg, k_avg = ep_r / n_b, ep_k / n_b
        history.append({"epoch": epoch, "recon": r_avg, "kl": k_avg})
        pbar.set_postfix(recon=f"{r_avg:.4f}", kl=f"{k_avg:.2f}")
        if epoch % args.print_every == 0 or epoch in (1, args.epochs):
            print(f"  ep {epoch:>4d}/{args.epochs}  recon={r_avg:.5f}  kl={k_avg:.2f}", flush=True)
    pbar.close()

    torch.save({"projector": proj.state_dict(),
                "args": vars(args),
                "d_in": d_in, "d_out": vae.d_latent,
                "text_encoder": args.text_encoder,
                "train_prompts": prompts,
                "example": task.NAME,
                "vae_ckpt": str(args.vae_ckpt)},
               args.out_dir / "projector.pt")
    with open(args.out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"done. {args.out_dir}/projector.pt  "
          f"recon={history[-1]['recon']:.5f}  kl={history[-1]['kl']:.2f}")


if __name__ == "__main__":
    main()
