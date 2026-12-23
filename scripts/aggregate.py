"""Aggregate the evaluation summaries of several seeds.

Reads every `<run_dir>/seed*/<eval_name>/summary.json` written by generate.py and reports
the mean and standard deviation over all generated models of all seeds.

Usage:
    python scripts/aggregate.py runs/cifar10_mobilenetv3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--eval_name", default="eval")
    args = ap.parse_args()

    files = sorted(args.run_dir.glob(f"seed*/{args.eval_name}/summary.json"))
    if not files:
        raise FileNotFoundError(f"no seed*/{args.eval_name}/summary.json under {args.run_dir}")

    values, per_seed = [], {}
    for f in files:
        s = json.load(open(f))
        per_seed[f.parent.parent.name] = {"mean": s["mean"], "std": s["std"], "n": s["n_samples"]}
        values += s["values"]
    v = np.array(values)
    result = {"metric": "acc", "n_seeds": len(files), "n_evaluations": int(v.size),
              "mean": float(v.mean()), "std": float(v.std()), "per_seed": per_seed}
    json.dump(result, open(args.run_dir / "summary.json", "w"), indent=2)

    for name, r in per_seed.items():
        print(f"  {name}: acc = {100 * r['mean']:.2f} +- {100 * r['std']:.2f}  (n={r['n']})")
    print(f"{len(files)} seeds, {v.size} evaluations: "
          f"acc = {100 * v.mean():.2f} +- {100 * v.std():.2f}")


if __name__ == "__main__":
    main()
