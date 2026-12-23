"""Stage 1: train the TokenVAE on a pool of checkpoints.

The VAE and the per-key normalization statistics are saved together in `vae_last.pt`:
    {"vae": ..., "normalizer": ..., "layout": ..., "args": ..., ...}

Usage:
    python scripts/train_stage1.py --example cifar10_mobilenetv3 \
        --out_dir runs/cifar10_mobilenetv3/stage1 \
        --epochs 300 --batch_size 2 --d_latent 8192 --dim_per_token 2048
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from _common import REPO_ROOT, load_example, load_ckpt_state_dict
sys.path.insert(0, str(REPO_ROOT))
from lpg import (
    filter_ckpt, KeyNormalizer,
    tokenize_state_dict, make_validity_mask, TokenVAE,
)


class TokenDataset(Dataset):
    """Token sequences of the pool, each stored as [D, seq_len]."""
    def __init__(self, tokens_list):
        self.items = [t.t().contiguous() for t in tokens_list]
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]


def collate(batch):
    return torch.stack(batch, dim=0)                              # [B, D, seq_len]


def lr_lambda_factory(warmup_epochs: int, decay_epochs: int, lr_min_ratio: float):
    def fn(ep):
        if warmup_epochs > 0 and ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = (ep - warmup_epochs) / max(1, decay_epochs - warmup_epochs)
        prog = max(0.0, min(1.0, prog))
        return lr_min_ratio + (1.0 - lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--kld_weight", type=float, default=0.0005)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--noise_std", type=float, default=0.1,
                    help="fixed std of the latent noise during training; "
                         "a negative value uses the learned sigma instead")
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--warmup_epochs", type=int, default=10)
    ap.add_argument("--lr_min", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--dim_per_token", type=int, default=2048)
    ap.add_argument("--vae_channels", nargs="+", type=int, default=[384, 768, 1536, 1536, 768, 384])
    ap.add_argument("--d_latent", type=int, default=8192)
    ap.add_argument("--kernel_size", type=int, default=7)
    ap.add_argument("--pe_d_layer", type=int, default=32)
    ap.add_argument("--pe_d_pos", type=int, default=32)
    ap.add_argument("--pe_d_type", type=int, default=32)

    ap.add_argument("--save_every_epochs", type=int, default=10)
    ap.add_argument("--print_every", type=int, default=10)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    task = load_example(args.example)
    ckpt_paths = sorted(Path(task.CKPT_DIR).glob("*.pth"))
    if not ckpt_paths:
        raise FileNotFoundError(f"no ckpts under {task.CKPT_DIR}")
    print(f"task   : {task.NAME}")
    print(f"    ckpts  : {len(ckpt_paths)} from {task.CKPT_DIR}")

    # filter, then per-key z-score statistics from the pool
    raw = [load_ckpt_state_dict(p) for p in ckpt_paths]
    filtered = [filter_ckpt(s, exclude_keys=getattr(task, "EXCLUDE_KEYS", ())) for s in raw]
    n_total = sum(v.numel() for v in filtered[0].values())
    print(f"    keys   : {len(filtered[0])}, total {n_total:,} params per ckpt")
    normalizer = KeyNormalizer.from_pool(filtered).to(device)
    print(f"    normalizer: {normalizer.extra_repr()}")

    # normalize and tokenize every checkpoint once
    layout = None
    tokens_list = []
    for fl in filtered:
        normed = normalizer.encode({k: v.to(device) for k, v in fl.items()})
        normed_cpu = {k: v.cpu() for k, v in normed.items()}
        tokens, layout = tokenize_state_dict(normed_cpu, dim_per_token=args.dim_per_token)
        tokens_list.append(tokens)
    print(f"    tokens : dim_per_token={args.dim_per_token}  seq_len={layout.seq_len}")

    validity_mask = make_validity_mask(layout).to(device)         # [seq_len, D]
    train_set = TokenDataset(tokens_list)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True,
        collate_fn=collate, pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    # VAE
    vae = TokenVAE(
        layout=layout, dim_per_token=args.dim_per_token,
        channels=tuple(args.vae_channels), d_latent=args.d_latent,
        kernel_size=args.kernel_size,
        pe_d_layer=args.pe_d_layer, pe_d_pos=args.pe_d_pos, pe_d_type=args.pe_d_type,
    ).to(device)
    np_ = vae.num_params()
    print("TokenVAE params:")
    for k, v in np_.items():
        print(f"     {k:<10s} {v:>12,}")

    optimizer = torch.optim.AdamW(vae.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    floor = (args.lr_min / args.lr) if args.lr > 0 else 0.0
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda_factory(args.warmup_epochs, args.epochs, floor)
    )

    print(f"Stage 1 training: epochs={args.epochs} batch={args.batch_size}")
    train_T = 0.0 if args.kld_weight <= 0.0 else args.temperature
    noise_std = args.noise_std if args.noise_std >= 0 else None
    history = []
    interrupted = False
    last_epoch = 0
    t0 = time.perf_counter()
    pbar = tqdm(range(1, args.epochs + 1), desc="epoch", unit="ep")
    try:
        for epoch in pbar:
            last_epoch = epoch
            vae.train()
            ep_r, ep_k, n_b = 0.0, 0.0, 0
            for batch in train_loader:
                batch = batch.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                out = vae(batch, validity_mask=validity_mask,
                          T=train_T, kld_weight=args.kld_weight, noise_std=noise_std)
                loss = out["total_loss"]
                if not torch.isfinite(loss):
                    print(f"  [ep {epoch}] non-finite loss; skipping")
                    continue
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(vae.parameters(), args.grad_clip)
                optimizer.step()
                ep_r += out["recon_loss"].item()
                ep_k += out["kld_loss"].item()
                n_b += 1
            scheduler.step()
            r_avg = ep_r / max(1, n_b)
            k_avg = ep_k / max(1, n_b)
            history.append({"epoch": epoch, "recon": r_avg, "kld": k_avg,
                            "lr": float(scheduler.get_last_lr()[0])})
            pbar.set_postfix(recon=f"{r_avg:.4f}", kld=f"{k_avg:.2f}")
            if epoch % args.print_every == 0 or epoch in (1, args.epochs):
                print(f"  ep {epoch:>4d}/{args.epochs}  recon={r_avg:.5f} "
                      f"kld={k_avg:.2f}  lr={scheduler.get_last_lr()[0]:.2e}",
                      flush=True)
            if epoch % args.save_every_epochs == 0 or epoch == args.epochs:
                torch.save({"vae": vae.state_dict(),
                            "normalizer": normalizer.state_dict(),
                            "layout": layout,
                            "args": vars(args), "epoch": epoch,
                            "example": task.NAME},
                           args.out_dir / "vae_last.pt")
                with open(args.out_dir / "history.json", "w") as f:
                    json.dump(history, f, indent=2)
    except KeyboardInterrupt:
        interrupted = True
        print(f"\nKeyboardInterrupt at epoch {last_epoch}; saving and exiting.")
    pbar.close()

    torch.save({"vae": vae.state_dict(),
                "normalizer": normalizer.state_dict(),
                "layout": layout,
                "args": vars(args), "epoch": last_epoch,
                "example": task.NAME, "interrupted": interrupted},
               args.out_dir / "vae_last.pt")
    with open(args.out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"{'interrupted' if interrupted else 'done'} at epoch {last_epoch}  "
          f"({(time.perf_counter()-t0)/60:.1f} min), saved {args.out_dir}/vae_last.pt")


if __name__ == "__main__":
    main()
