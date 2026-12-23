"""Sample N state_dicts from a trained TokenVAE (+ optional Projector)
and evaluate each against the task's downstream metric.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from _common import REPO_ROOT, load_example, load_ckpt_state_dict, complete_state_dict
sys.path.insert(0, str(REPO_ROOT))
from lpg.inference import DEFAULT_TEXT_ENCODER
from lpg import (
    KeyNormalizer, TokenVAE, Projector,
    sample_state_dict, encode_prompts,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", required=True)
    ap.add_argument("--vae_ckpt", type=Path, required=True)
    ap.add_argument("--proj_ckpt", type=Path, default=None)
    ap.add_argument("--out_dir", type=Path, required=True)

    ap.add_argument("--n_samples", type=int, default=10)
    ap.add_argument("--prompts", default="test", choices=["test", "train"],
                    help="which prompt split of the task to condition on")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="scale of the predicted sigma when sampling z ~ N(mu, sigma^2)")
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

    # VAE and normalizer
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
    normalizer = KeyNormalizer(keys=layout.keys).to(device).eval()
    normalizer.load_state_dict(bundle["normalizer"])
    print(f"loaded VAE and normalizer from {args.vae_ckpt}  d_latent={vae.d_latent}")

    # Projector (optional)
    proj = None; text_embs = None; prompts = None
    if args.proj_ckpt is not None:
        pb = torch.load(args.proj_ckpt, map_location="cpu", weights_only=False)
        proj = Projector(d_in=pb["d_in"], d_out=pb["d_out"],
                          d_hidden=pb["args"].get("d_hidden", 4096),
                          n_hidden=pb["args"].get("n_hidden", 2)).to(device).eval()
        proj.load_state_dict(pb["projector"])
        text_encoder = pb.get("text_encoder", DEFAULT_TEXT_ENCODER)
        split = task.TEST_PROMPTS if args.prompts == "test" else task.TRAIN_PROMPTS
        prompts = [split[i % len(split)] for i in range(args.n_samples)]
        print(f"loaded Projector from {args.proj_ckpt}; prompts={args.prompts}")
        text_embs = encode_prompts(prompts, model_name=text_encoder,
                                   device=str(device)).to(device)
    else:
        print("no projector given, sampling z ~ N(0, I)")

    # sample and save
    ckpt_paths = sorted(Path(task.CKPT_DIR).glob("*.pth"))
    template = load_ckpt_state_dict(ckpt_paths[0])
    norms = []; saved = []
    with torch.no_grad():
        for i in range(args.n_samples):
            torch.manual_seed(args.seed + 1000 * (i + 1))
            if proj is not None:
                mu, log_var = proj(text_embs[i:i+1])
                z = proj.sample(mu, log_var, T=args.temperature)
                gen_sd = sample_state_dict(vae, normalizer, z=z)
            else:
                gen_sd = sample_state_dict(vae, normalizer)
            full = complete_state_dict(gen_sd, template)
            norms.append(sum(v.abs().mean().item() for v in gen_sd.values()) / len(gen_sd))
            p = gen_dir / f"gen_{i:02d}.pth"
            torch.save(full, p)
            saved.append(p)
    print(f"saved {len(saved)} state dicts to {gen_dir}  mean|param|={np.mean(norms):.4f}")

    # downstream eval
    print("evaluating")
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
        print(f"  {p.name}: " + ", ".join(
            f"{k}={v:.4f}" for k, v in m.items() if isinstance(v, (int, float))))

    accs = [m["acc"] for m in metrics if "acc" in m]
    summary = {"task": task.NAME, "seed": args.seed, "n_samples": len(metrics),
               "metric": "acc", "values": accs, "samples": metrics,
               "prompts_used": prompts}
    if accs:
        a = np.array(accs)
        summary.update({"mean": float(a.mean()), "std": float(a.std()),
                        "min": float(a.min()), "max": float(a.max())})
        print("=" * 70)
        print(f"{task.NAME}  (n={len(a)}):")
        print(f"      acc = {a.mean():.4f} +- {a.std():.4f}  "
              f"(min={a.min():.4f}, max={a.max():.4f})")
    json.dump(summary, open(args.out_dir / "summary.json", "w"), indent=2)
    print(f"wrote {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
