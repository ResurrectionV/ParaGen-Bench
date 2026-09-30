# LPG — LLM-instructed Parameter Generation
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


