"""Sample N state_dicts from a trained TokenVAE (+ optional Projector) and
evaluate each against the task's downstream metric.

Two modes:
  - Stage-1 only:    z ~ N(0, I)
  - Stage-1+Stage-2: prompt → projector → μ ; z = μ + std·ε  (std=mem_noise)

Usage:
    # Stage-1 only
    python scripts/generate.py --example cifar10_mobilenetv3 \
        --vae_ckpt runs/cifar10_mobilenetv3/stage1/vae_last.pt \
        --n_samples 8 --out_dir runs/cifar10_mobilenetv3/eval_stage1_only

    # Stage-1 + Stage-2 (prompt-conditioned)
    python scripts/generate.py --example cifar10_mobilenetv3 \
        --vae_ckpt  runs/cifar10_mobilenetv3/stage1/vae_last.pt \
        --proj_ckpt runs/cifar10_mobilenetv3/stage2/projector.pt \
        --prompts paraphrase_8  --out_dir runs/cifar10_mobilenetv3/eval_stage2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from _common import REPO_ROOT, load_example, load_ckpt_state_dict, merge_with_oracle
sys.path.insert(0, str(REPO_ROOT))
from l2w import (
    TokenVAE, Projector,
    sample_state_dict, generate_state_dict, encode_prompt,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", required=True)
    ap.add_argument("--vae_ckpt", type=Path, required=True)
    ap.add_argument("--proj_ckpt", type=Path, default=None,
                    help="if set, run Stage-1+Stage-2 with this Projector")
    ap.add_argument("--out_dir", type=Path, required=True)

    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--prompts", default="single",
                    choices=["single", "paraphrase_8"],
                    help="single = task.PROMPT; paraphrase_8 = task.SAMPLE_PROMPTS")
    ap.add_argument("--mem_noise", type=float, default=0.0,
                    help="add Gaussian noise to projected μ (Stage-2 mode only)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gen_dir = args.out_dir / "samples"
    gen_dir.mkdir(parents=True, exist_ok=True)
    for f in gen_dir.glob("*.pth"):
        f.unlink()

    task = load_example(args.example)

    # ---- 1) load VAE ----
    bundle = torch.load(args.vae_ckpt, map_location="cpu", weights_only=False)
    sa = bundle["args"]; layout = bundle["layout"]; stats = bundle["stats"]
    vae = TokenVAE(
        layout=layout, dim_per_token=sa["dim_per_token"],
        channels=tuple(sa["vae_channels"]), d_latent=sa["d_latent"],
        kernel_size=sa.get("kernel_size", 7),
        pe_d_layer=sa.get("pe_d_layer", 32),
        pe_d_pos=sa.get("pe_d_pos", 32),
        pe_d_type=sa.get("pe_d_type", 32),
    ).to(device).eval()
    vae.load_state_dict(bundle["model"])
    print(f"==> loaded VAE from {args.vae_ckpt}  d_latent={vae.d_latent}")

    # ---- 2) load Projector (optional) ----
    proj = None; text_emb = None; prompts = None
    if args.proj_ckpt is not None:
        pb = torch.load(args.proj_ckpt, map_location="cpu", weights_only=False)
        proj = Projector(d_in=pb["d_in"], d_out=pb["d_out"],
                          d_hidden=pb["args"].get("d_hidden", 4096),
                          n_hidden=pb["args"].get("n_hidden", 2)).to(device).eval()
        proj.load_state_dict(pb["model"])
        text_encoder = pb.get("text_encoder", "sentence-transformers/all-MiniLM-L12-v2")
        if args.prompts == "single":
            prompts = [task.PROMPT] * args.n_samples
        else:
            prompts = list(task.SAMPLE_PROMPTS[: args.n_samples])
            while len(prompts) < args.n_samples:
                prompts.append(task.PROMPT)
        print(f"==> loaded Projector from {args.proj_ckpt}; prompts mode = {args.prompts}")
        # cache prompt embs
        text_embs = []
        for p in prompts:
            text_embs.append(encode_prompt(p, model_name=text_encoder,
                                            device=str(device)))
        text_embs = torch.stack(text_embs, dim=0).to(device)         # [N, d_in]
    else:
        print(f"==> no Projector — sampling z ~ N(0, I) (Stage-1 only)")

    # ---- 3) sample N → save ----
    # use first oracle ckpt to fill non-float / scalar buffers (num_batches_tracked etc.)
    ckpt_paths = sorted(Path(task.CKPT_DIR).glob("*.pth"))
    oracle_full = load_ckpt_state_dict(ckpt_paths[0])
    norms = []
    saved = []
    with torch.no_grad():
        for i in range(args.n_samples):
            torch.manual_seed(args.seed + 1000 * (i + 1))
            if proj is not None:
                mu = proj(text_embs[i:i+1])
                if args.mem_noise > 0:
                    mu = mu + args.mem_noise * torch.randn_like(mu)
                gen_sd = sample_state_dict(vae, stats, z=mu)
            else:
                gen_sd = sample_state_dict(vae, stats)
            full = merge_with_oracle(gen_sd, oracle_full)
            norms.append(sum(v.abs().mean().item() for v in gen_sd.values()) / len(gen_sd))
            p = gen_dir / f"gen_{i:02d}.pth"
            torch.save(full, p)
            saved.append(p)
    print(f"==> saved {len(saved)} state_dicts to {gen_dir}  "
          f"mean|param|={np.mean(norms):.4f}")

    # ---- 4) downstream eval ----
    print(f"==> running task eval ..")
    eval_model = task.build_target_model(device)
    test_loader = task.make_test_loader()
    metrics = []
    for p in saved:
        sd = torch.load(p, map_location="cpu", weights_only=False)
        sd = {k: (v.to(torch.float32) if torch.is_tensor(v) and v.is_floating_point() else v)
              for k, v in sd.items()}
        eval_model.load_state_dict(sd, strict=True)
        m = task.evaluate(eval_model, test_loader, device)
        metrics.append({**m, "ckpt": str(p)})
        print(f"  {p.name}: " + ", ".join(f"{k}={v:.4f}" for k, v in m.items() if isinstance(v, (int, float))))

    # ---- 5) summary ----
    accs = [m["acc"] for m in metrics if "acc" in m]
    summary = {"task": task.NAME, "n_samples": len(metrics),
               "metric": "acc", "values": accs, "samples": metrics,
               "prompts_used": prompts}
    if accs:
        a = np.array(accs)
        summary.update({"mean": float(a.mean()), "std": float(a.std()),
                        "min": float(a.min()), "max": float(a.max())})
        print("=" * 70)
        print(f"==> {task.NAME}  (n={len(a)}):")
        print(f"      acc = {a.mean():.4f} ± {a.std():.4f}  "
              f"(min={a.min():.4f}, max={a.max():.4f})")
    json.dump(summary, open(args.out_dir / "summary.json", "w"), indent=2)
    print(f"==> wrote {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
