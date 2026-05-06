# l2w — text-to-weights via TokenVAE + Projector

Two-stage parameter generation: Stage-1 learns a VAE on tokenised state-dicts,
Stage-2 learns a text-conditioned Projector that emits the VAE's latent μ.
Inference is a single forward pass.

```
state_dict ──tokenize──► tokens ──TokenVAE──► z (latent)
                                              ▲
                                              │ Projector(text_embedding)
                                              │
                                          prompt
```

## Layout

```
l2w/
├── l2w/                          # the package
│   ├── tokenize.py               # state_dict ↔ tokens, normalize, layout
│   ├── pe.py                     # structural positional embedding
│   ├── token_vae.py              # Stage-1 TokenVAE
│   ├── projector.py              # Stage-2 Projector (text emb → μ)
│   └── inference.py              # text → state_dict
├── scripts/
│   ├── train_stage1.py           # Stage-1 trainer (CLI)
│   ├── train_stage2.py           # Stage-2 trainer (CLI)
│   ├── generate.py               # sample + downstream eval (CLI)
│   └── _common.py                # shared helpers
├── examples/
│   └── cifar10_mobilenetv3.py    # one example task module (template)
└── pipeline_cifar10_mobilenetv3.sh   # end-to-end runner
```

## Quick start (CIFAR-10 / MobileNetV3-Large example)

Pre-requisite: a directory of collect ckpts (`*.pth`, each a MobileNetV3-Large
state_dict trained on CIFAR-10). Point the example at it via env var:

```bash
export L2W_CIFAR10_MOBILENETV3_CKPT_DIR=/path/to/collect/checkpoint
export L2W_DATA_ROOT=/path/to/torchvision/data    # CIFAR-10 download/cache root

bash pipeline_cifar10_mobilenetv3.sh 0
```

This runs:

1. **Stage-1**: `scripts/train_stage1.py` — fits TokenVAE on collect ckpts → `runs/cifar10_mobilenetv3/stage1/vae_last.pt`
2. **Stage-2**: `scripts/train_stage2.py` — trains Projector aligning prompt → μ → `runs/cifar10_mobilenetv3/stage2/projector.pt`
3. **Generate (Stage-1 only)**: prior sampling, `--proj_ckpt` not passed
4. **Generate (Stage-1 + Stage-2)**: prompt-conditioned via 8 paraphrases

Each generate call writes `summary.json` with per-sample acc and mean ± std.

Override knobs via env vars:

```bash
EPOCHS_S1=300 BS=8 DLATENT=512 bash pipeline_cifar10_mobilenetv3.sh 0
```

## Add a new task

Copy `examples/cifar10_mobilenetv3.py` and adapt the 6 fields:

| Symbol            | What                                                        |
|-------------------|-------------------------------------------------------------|
| `NAME`            | str tag, used in run-dirs and summary                       |
| `CKPT_DIR`        | directory of `*.pth` collect ckpts                          |
| `PROMPT`          | a single text used for Stage-2 (single-prompt training)     |
| `SAMPLE_PROMPTS`  | list of paraphrases for diverse sampling at inference       |
| `EXCLUDE_KEYS`    | tuple of state_dict keys to skip (e.g. huge embeddings)     |
| `build_target_model(device)` | nn.Module constructor for downstream eval        |
| `make_test_loader()`         | DataLoader for the eval set                      |
| `evaluate(model, loader, device)` | dict of metrics, must include `"acc"`        |

Then run any of the 3 CLI scripts with `--example <new_task_name>`.

## API (programmatic use)

```python
import torch
from l2w import (
    filter_ckpt, compute_stats, normalize_ckpt, tokenize_state_dict,
    TokenVAE, generate_state_dict,
)

# offline pre-processing
filtered = [filter_ckpt(sd) for sd in raw_ckpts]
stats = compute_stats(filtered)
norm  = normalize_ckpt(filtered[0], stats)
tokens, layout = tokenize_state_dict(norm, dim_per_token=1024)

# build model from layout
vae = TokenVAE(layout=layout, dim_per_token=1024,
               channels=(64,128,256,256), d_latent=256, kernel_size=7)
# … train (see scripts/train_stage1.py) …

# inference
sd = generate_state_dict(vae, stats, seed=42)            # Stage-1 only
# or
sd = generate_state_dict(vae, stats, projector=proj, prompt="my task description")
```

## Notes

- `TokenVAE.encode` accepts NaN-padded tokens; padding contributes 0 to recon loss
  via the mask in `forward()`.
- `compute_stats` log-pivots `running_var` keys so the VAE regresses on a
  near-Gaussian distribution — important for any model using BatchNorm.
- `merge_with_oracle` (in `scripts/_common.py`) re-injects scalar buffers
  (`num_batches_tracked` etc.) from a reference ckpt before strict-load eval.
