<h1 align="center">ParaGen-Bench</h1>

<p align="center">
A Benchmark for Neural Network Parameter Generation (ICLR 2027)
</p>

<p align="center">
<a href="https://openreview.net/forum?id=Bei9paiRkB">Paper</a> ·
<a href="https://huggingface.co/datasets/AnonymousAuthorEE33/ParaGen-Bench">Benchmark Dataset</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="#lpg">LPG</a> ·
<a href="#citation">Citation</a>
</p>

## News

- **[2026-12]** The benchmark dataset is available
  ([Hugging Face](https://huggingface.co/datasets/AnonymousAuthorEE33/ParaGen-Bench)).
- **[2026-12]** ParaGen-Bench is accepted to ICLR 2027! 🎉
  ([OpenReview](https://openreview.net/forum?id=Bei9paiRkB))

## Overview

<p align="center">
<img src="figures/Overview.png" alt="Overview of ParaGen-Bench" width="100%">
</p>

Neural network parameter generation is a paradigm of producing the trained weights of a target
network through a learned generator. It has emerged as a new direction for acquiring model
parameters beyond hand-designed algorithms and backpropagation. However, the field still lacks
a benchmark that enables comprehensive and standardized comparison across existing methods and
provides a systematic understanding of the current state of development. To close this gap, we
introduce ParaGen-Bench, the first benchmark for neural network parameter generation, covering
image classification, text classification, image segmentation, reasoning, coding, multimodal
understanding, and reinforcement learning. It comprises 44,000 trained checkpoints across 41
architectures and 29 datasets, each paired with 50 paraphrased prompts and structured metadata
capturing training trajectories and hyperparameters. We conduct a comprehensive evaluation of
ten representative methods spanning three paradigms: diffusion-based, hypernetwork-based, and
large language model (LLM)-conditioned approaches. Results show that larger and more
structurally complex target models exhibit greater performance gaps, parameter errors cause
particularly severe downstream degradation in image segmentation and reinforcement learning,
and gaps remain between generated and trained LoRA adapters across reasoning, coding, and
multimodal tasks. Finally, we propose simple yet effective LLM-instructed parameter generation
(LPG), a two-stage baseline that combines structure-aware weight tokenization with
prompt-conditioned latent generation.

## Benchmark at a glance

| Domain | Architectures | Datasets | Target | Metric | Pairs | Checkpoints | Prompts |
|---|---|---|---|---|---|---|---|
| Image classification | MLP-mini, CNN-mini, ResNet-mini, ViT-mini, ResNet-18, MobileNetV3-Large, ConvNeXt-Pico, ViT-Small, ConvNeXt-Tiny, MobileNetV4-Hybrid-Large-075 | MNIST, CIFAR-10, SVHN, Fashion-MNIST, TinyImageNet | Full | Accuracy | 50 | 10,000 | 2,500 |
| Text classification | MLP-mini, RNN, LSTM, Transformer-mini, BERT-tiny, BERT-Base, DistilBERT, RoBERTa-Base, GPT-2 Small, T5-Small, DeBERTa-v3-Small, ELECTRA-Small, DeBERTa-v3-XSmall, DistilRoBERTa-Base | SST-2, AG News, IMDB, TREC, GoEmotions | Full | Accuracy, micro-F1, macro-F1 | 70 | 14,000 | 3,500 |
| Image segmentation | UNet-mini, SegNet-mini, ViT-mini, MobileNetV3-Small, DeepLabV3-ResNet50, FCN-ResNet50, SegFormer-B2 | Oxford-IIIT Pet, ISIC2018, CamVid, Pascal Context, VOC2012 | Full | mIoU, Dice | 35 | 7,000 | 1,750 |
| Mathematical reasoning | Llama-3.2-1B, Llama-3.2-3B, Qwen3-1.7B-Base, Qwen3-4B-Base, Gemma-2-2B, Gemma-3-1B | GSM8K, MATH, AQuA-RAT, MathQA | LoRA | Pass@1, Accuracy | 24 | 2,400 | 1,200 |
| Code generation | same six LLMs | MBPP, APPS, KodCode-V1 (12 subsets) | LoRA | Pass@1 | 84 | 8,400 | 4,200 |
| Multimodal understanding | Qwen3-VL-2B-Instruct, Qwen3-VL-4B-Instruct, InternVL3-2B, Gemma-3-4B-IT | ScienceQA, A-OKVQA, ChartQA, MMMU | LoRA | Accuracy | 16 | 1,600 | 800 |
| Reinforcement learning | MLP-based PPO and DQN agents | CartPole-v1, Acrobot-v1, LunarLander-v3 | Full | Episodic return | 6 | 600 | 300 |
| **Total** | **41** | **29** | | | **285** | **44,000** | **14,250** |

The benchmark contains 10,000 (22.7%) checkpoints for image classification, 14,000 (31.8%) for
text classification, 7,000 (15.9%) for image segmentation, 2,400 (5.5%) for mathematical
reasoning, 8,400 (19.1%) for code generation, 1,600 (3.6%) for multimodal understanding, and
600 (1.4%) for reinforcement learning. The corresponding prompt annotations are 2,500 (17.5%),
3,500 (24.6%), 1,750 (12.3%), 1,200 (8.4%), 4,200 (29.5%), 800 (5.6%), and 300 (2.1%). Each
architecture–dataset pair is associated with 50 natural-language prompts, resulting in 14,250
prompt annotations across 285 pairs.

<p align="center">
<img src="figures/Dataset_Statistics.png" alt="Dataset statistics" width="60%">
<br>
<em>Dataset statistics.</em>
</p>

## Installation

```bash
git clone https://github.com/ResurrectionV/ParaGen-Bench.git
cd ParaGen-Bench
conda create -n paragen python=3.12 -y && conda activate paragen
pip install -r requirements.txt
```

No container is needed. The code generation pairs execute model-written programs during
evaluation, so run those evaluations in an isolated environment.

## Quick start

Download the metadata and the pool of one pair, then load a checkpoint.

```python
import glob, json, torch
from huggingface_hub import snapshot_download

REPO = "AnonymousAuthorEE33/ParaGen-Bench"
task, cell = "image_classification", "image_cnn__cifar10"
arch, dataset = cell.split("__")

root = snapshot_download(REPO, repo_type="dataset", allow_patterns=[
    f"ckpt/{task}/{cell}/*",              # checkpoint pool
    f"zoo/{dataset}/{arch}/*",            # trained model
    f"prompt/{task}/{cell}.json",         # 50 prompts
    f"metadata/registry/{task}.json",     # metadata
])

registry = json.load(open(f"{root}/metadata/registry/{task}.json"))
run = next(r for m in registry["models"] if m["model_name"] == arch
             for r in m["runs"] if r["dataset"] == dataset and r.get("pool_path"))

pool = sorted(glob.glob(f"{root}/{run['pool_path']}/*.pth"))
state_dict = torch.load(pool[0], map_location="cpu")["model_state_dict"]
prompts = json.load(open(f"{root}/prompt/{task}/{cell}.json"))   # keys: train / val / test
```

LoRA pairs store one PEFT adapter per directory:

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(run["base_model_name"])
model = PeftModel.from_pretrained(base, f"{root}/{run['pool_path']}/step00201")
```

The dataset card on the Hub documents the remaining cases (text classification, reinforcement
learning, multimodal pairs).

## Data format

<p align="center">
<img src="figures/Construction_Pipeline.png" alt="Construction pipeline" width="100%">
<br>
<em>Construction pipeline.</em>
</p>

```
metadata/registry/<task>.json                  one registry per task
metadata/configs/<task>/<cell>/<model_id>/     config.json, collect_config.json
prompt/<task>/<cell>.json                      50 prompts, 30 / 10 / 10
zoo/<dataset>/<arch>/<model_id>                trained model
ckpt/<task>/<cell>/<model_id>/                 checkpoint pool
```

`<cell>` is the pair key `<arch>__<dataset>`. Each pair has three metadata files.

**`config.json`: how the trained model was obtained.** Initialisation, optimiser, learning
rate, schedule, epochs, batch size, seed, and which parameters are trained.

**`collect_config.json`: how the pool was collected.** Every pool is a stretch of the
optimisation trajectory that starts at the trained model:

1. Train the target model to convergence and select the checkpoint with the best validation
   performance.
2. Continue optimisation from this checkpoint with a newly initialised optimiser and a
   learning rate selected for the pair.
3. Save consecutive checkpoints until the pool is full: 200 for image classification, text
   classification and image segmentation; 100 for mathematical reasoning, code generation,
   multimodal understanding and reinforcement learning.

The learning rate, the stabilisation period and the save interval of a pair are recorded in
its `collect_config.json`.

**Registry record: results and paths.** For every pair the registry stores

- the identity of the pair (task, architecture or base model, dataset, model id),
- the training and collection hyperparameters,
- the loss and validation trajectories,
- the performance of the trained model and of the pool checkpoints,
- the parameter counts and the hardware, and
- `ckpt_path` (trained model) and `pool_path` (pool).

LoRA records also store the base-model identifier, the rank, the scaling factor and the target
modules.

## Evaluation

All methods generate parameters for the same target model and are scored on the same
downstream test set.

1. Train the generator on the checkpoint pool of the pair. Prompt-conditioned methods use the
   30 training prompts and are evaluated on the 10 held-out test prompts. Data-conditioned
   methods take their conditioning examples from the task data. Unconditional methods receive
   no condition.
2. Generate parameters and load them into the target architecture.
3. Score them with the task metric. The reported number is always downstream performance, not
   reconstruction error in parameter space.
4. Train each generator with 5 random seeds and sample 10 parameter sets per seed. Report the
   mean and the standard deviation over the 50 evaluations. Deterministic generators are
   aggregated over the 5 seeds.

Generator checkpoints are selected without the downstream test set. The trained model of each
pair is the reference value.

## Baselines

The paper evaluates ten methods and our LPG.

| Paradigm | Method | Condition | Code |
|---|---|---|---|
| Diffusion | P-Diff | none | [NUS-HPC-AI-Lab/Neural-Network-Diffusion](https://github.com/NUS-HPC-AI-Lab/Neural-Network-Diffusion) |
| Diffusion | RPG | none | [NUS-HPC-AI-Lab/Recurrent-Parameter-Generation](https://github.com/NUS-HPC-AI-Lab/Recurrent-Parameter-Generation) |
| Diffusion | D2NWG | dataset samples | [sorobedio/DNNWG](https://github.com/sorobedio/DNNWG) |
| Diffusion | TINA | prompt | reimplemented from the paper |
| Diffusion | LoRAGen | prompt | [tsinghua-fib-lab/LoRAGen](https://github.com/tsinghua-fib-lab/LoRAGen) |
| Hypernetwork | SANE | none | [HSG-AIML/SANE](https://github.com/HSG-AIML/SANE) |
| Hypernetwork | HyperTransformer | support set | reimplemented in PyTorch from the paper |
| Hypernetwork | DnD | unlabeled task prompts | [jerryliang24/Drag-and-Drop-LLMs](https://github.com/jerryliang24/Drag-and-Drop-LLMs) |
| Hypernetwork | T2L | task description | [SakanaAI/text-to-lora](https://github.com/SakanaAI/text-to-lora) |
| LLM-conditioned | NeuroGen | instruction and data samples | — |
| LLM-conditioned | **LPG (ours)** | prompt | this repository |

The generator configuration of every method is listed in Appendix A.4 of the paper.

## LPG

`lpg/` contains our baseline, LLM-instructed Parameter Generation. Stage 1 trains a VAE over
structure-aware weight tokens. Stage 2 trains a lightweight MLP projector that maps the prompt
embedding of a frozen language model into the VAE latent space.

```
lpg/                  tokenisation, positional embedding, token VAE, projector, inference
scripts/              train_stage1.py, train_stage2.py, generate.py
examples/             one task module per pair (template: cifar10_mobilenetv3.py)
```

Run the full pipeline on CIFAR-10 / MobileNetV3-Large:

```bash
export LPG_CIFAR10_MOBILENETV3_CKPT_DIR=/path/to/pool    # directory of *.pth checkpoints
export LPG_DATA_ROOT=./data
bash pipeline_cifar10_mobilenetv3.sh 0                   # argument: GPU id
```

The script trains both stages, generates parameters and writes the scores to
`runs/cifar10_mobilenetv3/eval_stage2/summary.json`. To run another pair, copy the example
module and adapt the checkpoint directory, the model constructor and the evaluation function.

## Citation

```bibtex
@inproceedings{li2027paragenbench,
  title     = {{ParaGen-Bench}: A Benchmark for Neural Network Parameter Generation},
  author    = {Li, Chenjia and Huang, Ruiquan and Zhang, Yusen and Li, Xi and Wang, Jiaqi},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=Bei9paiRkB}
}
```

## License

The code in this repository is released under the MIT License. The LoRA checkpoints are
derivatives of their base models and remain subject to the licenses of those models.

## Contact

Please open an issue in this repository.
