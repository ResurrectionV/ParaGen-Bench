<h1 align="center">ParaGen-Bench</h1>

<p align="center">
A benchmark for neural network parameter generation across seven tasks.
</p>

<p align="center">
<a href="TODO-paper-link">Paper (ICLR 2027)</a> ·
<a href="https://huggingface.co/datasets/AnonymousAuthorEE33/ParaGen-Bench">Checkpoint pools</a> ·
<a href="#citation">Citation</a>
</p>

<!-- TODO: overview figure -->

## Overview

Parameter generation methods produce the weights of a target network with a generative model
instead of training the network. ParaGen-Bench gives these methods a common set of targets and
a common evaluation protocol.

The benchmark is organised in **cells**. A cell is one `<architecture>__<dataset>` pair with

- a converged **base checkpoint**,
- a **checkpoint pool** collected from it (100 or 200 checkpoints),
- 50 **text prompts** describing the target model (30 train / 10 val / 10 test), and
- a **registry record** with the training configuration, the collection configuration and the
  score of the base checkpoint and of the pool.

A generator is trained on the pool of a cell. Its generated weights are loaded into the target
architecture and scored on the cell's dataset.

## Benchmark at a glance

| Task | Targets | Datasets | Cells | Pool size | Metric |
|---|---|---|---|---|---|
| Image classification | 10 architectures (MLP, CNN, ResNet, ConvNeXt, MobileNet, ViT) | CIFAR-10, Fashion-MNIST, MNIST, SVHN, Tiny-ImageNet | 50 | 200 | accuracy |
| Text classification | 14 architectures (MLP, RNN, LSTM, BERT, RoBERTa, DeBERTa, ELECTRA, GPT-2, T5) | AG News, GoEmotions, IMDb, SST-2, TREC | 70 | 200 | accuracy / micro-F1 |
| Image segmentation | 10 architectures (FCN, U-Net, SegNet, LR-ASPP, DeepLabV3, SegFormer) | CamVid, ISIC 2018, Oxford-IIIT Pet, PASCAL Context, PASCAL VOC 2012 | 44 | 200 | mIoU |
| Reinforcement learning | DQN, PPO | Acrobot, CartPole, LunarLander | 6 | 100 | episodic return |
| Code generation | LoRA on 6 LLMs (Qwen3 1.7B/4B, Llama-3.2 1B/3B, Gemma-2 2B, Gemma-3 1B) | MBPP, APPS, 12 KodCode subsets | 77 | 100 | pass@1 |
| Mathematical reasoning | LoRA on the same 6 LLMs | GSM8K, MATH, MathQA, AQuA | 23 | 100 | exact match |
| Multimodal understanding | LoRA on 4 VLMs (Qwen3-VL 2B/4B, InternVL3 2B, Gemma-3 4B) | ScienceQA, A-OKVQA, ChartQA, MMMU | 15 | 100 | answer match |
| **Total** | | | **285** | **44,900 checkpoints** | |

<!-- TODO: check the counts against the final paper tables -->

All LoRA adapters use rank 16, alpha 32, and are attached to the attention and MLP projections
of the language model.

## Installation

```bash
git clone https://github.com/ResurrectionV/ParaGen-Bench.git
cd ParaGen-Bench
conda create -n paragen python=3.10 -y && conda activate paragen
pip install -r requirements.txt   # TODO: add requirements.txt
```

No container is needed. The code generation cells execute model-written programs during
evaluation, so run those evaluations in an isolated environment.

## Quick start

Download the metadata and the pool of one cell, then load a checkpoint.

```python
import glob, json, torch
from huggingface_hub import snapshot_download

REPO = "AnonymousAuthorEE33/ParaGen-Bench"
task, cell = "image_classification", "image_cnn__cifar10"
arch, dataset = cell.split("__")

root = snapshot_download(REPO, repo_type="dataset", allow_patterns=[
    f"ckpt/{task}/{cell}/*",              # checkpoint pool
    f"zoo/{dataset}/{arch}/*",            # base checkpoint
    f"prompt/{task}/{cell}.json",         # 50 prompts
    f"metadata/registry/{task}.json",     # registry
])

registry = json.load(open(f"{root}/metadata/registry/{task}.json"))
run = next(r for m in registry["models"] if m["model_name"] == arch
             for r in m["runs"] if r["dataset"] == dataset and r.get("pool_path"))

pool = sorted(glob.glob(f"{root}/{run['pool_path']}/*.pth"))
state_dict = torch.load(pool[0], map_location="cpu")["model_state_dict"]
prompts = json.load(open(f"{root}/prompt/{task}/{cell}.json"))   # keys: train / val / test
```

LoRA cells store one PEFT adapter per directory:

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(run["base_model_name"])
model = PeftModel.from_pretrained(base, f"{root}/{run['pool_path']}/step00201")
```

The dataset card on the Hub documents the remaining cases (text classification, reinforcement
learning, multimodal cells).

## Data format

```
metadata/registry/<task>.json                  one registry per task
metadata/configs/<task>/<cell>/<model_id>/     config.json, collect_config.json
prompt/<task>/<cell>.json                      50 prompts, 30 / 10 / 10
zoo/<dataset>/<arch>/<model_id>                base checkpoint
ckpt/<task>/<cell>/<model_id>/                 checkpoint pool
```

Each cell has three metadata files.

**`config.json`: how the base checkpoint was trained.** Initialisation (random, pretrained
weights, or a frozen language model with a new LoRA adapter), optimiser, learning rate, schedule,
epochs, batch size, seed, and which parameters are trained.

**`collect_config.json`: how the pool was collected.** Every pool is a short stretch of the
optimisation trajectory that starts at the base checkpoint:

1. Load the base checkpoint and keep the same set of trainable parameters.
2. Continue training with a small learning rate and a new seed.
3. Discard the first 200 steps.
4. Save a checkpoint at a fixed interval until the pool is full.

| Task | Learning rate | Save interval | Pool size |
|---|---|---|---|
| Image classification, image segmentation | 1e-5 | every step | 200 |
| Text classification | 1e-6 | fixed interval, set per cell | 200 |
| Reinforcement learning | 1e-4 | every 200 environment steps | 100 |
| LoRA (code, math, multimodal) | 1e-4 or 3e-5 | every step | 100 |

<!-- TODO: the values above are from representative cells; confirm they hold for every cell of a task -->

**Registry record: results and paths.** For every cell the registry stores

- the identity of the cell (task, architecture or base model, dataset, model id),
- the training and collection hyperparameters,
- the score of the base checkpoint and the scores of the pool (mean, standard deviation,
  minimum, maximum),
- the evaluation protocol (split, number of examples, metric, decoding budget for LLM cells),
- the parameter counts and the hardware, and
- `ckpt_path` (base checkpoint) and `pool_path` (pool).

## Evaluation

A generator is evaluated per cell:

1. Train the generator on the checkpoint pool of the cell. Conditional generators use the
   training prompts.
2. Generate weights and load them into the target architecture.
3. Score them with the metric and the split recorded in the registry.
4. Report the mean and the standard deviation over 10 generated samples.

<!-- TODO: confirm "10 samples" matches the paper -->

Two reference values come with every cell: the score of the base checkpoint and the mean score
of the pool. A generated model that matches the pool mean has reached the quality of its
training data.

## Baselines

The paper evaluates the following methods. We link to the official implementations.

| Method | Condition | Code |
|---|---|---|
| P-Diff | none | [NUS-HPC-AI-Lab/Neural-Network-Diffusion](https://github.com/NUS-HPC-AI-Lab/Neural-Network-Diffusion) |
| RPG | class / task embedding | [NUS-HPC-AI-Lab/Recurrent-Parameter-Generation](https://github.com/NUS-HPC-AI-Lab/Recurrent-Parameter-Generation) |
| SANE | none | [HSG-AIML/SANE](https://github.com/HSG-AIML/SANE) |
| D2NWG | dataset images | [sorobedio/DNNWG](https://github.com/sorobedio/DNNWG) |
| TINA | text | TODO |
| HyperTransformer | support set | TODO |
| NeuroGen | text | TODO |
| DnD | prompts | [jerryliang24/Drag-and-Drop-LLMs](https://github.com/jerryliang24/Drag-and-Drop-LLMs) |
| T2L | task description | TODO |
| **LPG (ours)** | text | this repository |

The generator configurations used for each method are listed in the appendix of the paper.

## LPG

`lpg/` contains our method, LLM-instructed Parameter Generation. It has two stages: a token VAE
over the checkpoint pool, and a projector that maps a text embedding to the latent mean.

```
lpg/                  tokenisation, positional embedding, token VAE, projector, inference
scripts/              train_stage1.py, train_stage2.py, generate.py
examples/             one task module per cell (template: cifar10_mobilenetv3.py)
```

Run the full pipeline on CIFAR-10 / MobileNetV3-Large:

```bash
export LPG_CIFAR10_MOBILENETV3_CKPT_DIR=/path/to/pool    # directory of *.pth checkpoints
export LPG_DATA_ROOT=./data
bash pipeline_cifar10_mobilenetv3.sh 0                   # argument: GPU id
```

The script trains both stages, generates weights and writes the scores to
`runs/cifar10_mobilenetv3/eval_stage2/summary.json`. To run another cell, copy the example
module and adapt the checkpoint directory, the model constructor and the evaluation function.

## Citation

```bibtex
TODO
```

## License

The code in this repository is released under the MIT License. The LoRA checkpoints are
derivatives of their base models and remain subject to the licenses of those models.

## Contact

TODO
