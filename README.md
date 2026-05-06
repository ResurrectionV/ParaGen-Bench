# l2w — LLM-to-Weight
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
    filter_ckpt, LearnableNormalizer,
    tokenize_state_dict, make_validity_mask,
    TokenVAE, generate_state_dict,
)

# 1) filter + per-key learnable affine (init from collect)
filtered = [filter_ckpt(sd) for sd in raw_ckpts]
normalizer = LearnableNormalizer.from_collect(filtered)

# 2) tokenise (zero-pad; mask drives the recon loss)
normed = normalizer.encode(filtered[0])
tokens, layout = tokenize_state_dict(normed, dim_per_token=1024)
mask = make_validity_mask(layout)

# 3) build VAE (the normaliser trains jointly with it)
vae = TokenVAE(layout=layout, dim_per_token=1024,
               channels=(64, 128, 256, 256), d_latent=256, kernel_size=7)
# … train (see scripts/train_stage1.py); pass `validity_mask=mask` to vae(...) …

# 4) inference
sd = generate_state_dict(vae, normalizer, seed=42)              # Stage-1 only
sd = generate_state_dict(vae, normalizer,
                         projector=proj, prompt="my task description")
