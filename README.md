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

## Quick start

Download the metadata and the prompts of one pair, look up its checkpoint pool in the registry,
then download the pool and load a checkpoint.

```python
import glob, json, torch
from huggingface_hub import snapshot_download

REPO = "AnonymousAuthorEE33/ParaGen-Bench"
task, cell = "image_classification", "image_cnn__cifar10"
arch, dataset = cell.split("__")

root = snapshot_download(REPO, repo_type="dataset", allow_patterns=[
    f"metadata/registry/{task}.json",     # metadata
    f"prompt/{task}/{cell}.json",         # 50 prompts
])

registry = json.load(open(f"{root}/metadata/registry/{task}.json"))
run = next(r for m in registry["models"] if m["model_name"] == arch
             for r in m["runs"] if r["dataset"] == dataset and r.get("pool_path"))

snapshot_download(REPO, repo_type="dataset", allow_patterns=[f"{run['pool_path']}/*"])
pool = sorted(glob.glob(f"{root}/{run['pool_path']}/*.pth"))   # 200 checkpoints
state_dict = torch.load(pool[0], map_location="cpu")["model_state_dict"]
prompts = json.load(open(f"{root}/prompt/{task}/{cell}.json"))   # keys: train / val / test
```

LoRA pairs store one PEFT adapter per directory. With `run` looked up in the same way for a
LoRA pair, e.g. `mathematical_reasoning` and `qwen3_1p7b__gsm8k`:

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(run["base_model_name"])
model = PeftModel.from_pretrained(base, f"{root}/{run['pool_path']}/step00201")
```

## Dataset construction pipeline

<p align="center">
<img src="figures/Construction_Pipeline.png" alt="Construction pipeline" width="100%">
</p>

## Baselines

The paper evaluates ten methods and our LPG.

| Paradigm | Method | Condition | Code |
|---|---|---|---|
| Diffusion | P-Diff | none | [NUS-HPC-AI-Lab/Neural-Network-Diffusion](https://github.com/NUS-HPC-AI-Lab/Neural-Network-Diffusion) |
| Diffusion | RPG | none | [NUS-HPC-AI-Lab/Recurrent-Parameter-Generation](https://github.com/NUS-HPC-AI-Lab/Recurrent-Parameter-Generation) |
| Diffusion | D2NWG | data samples | [sorobedio/DNNWG](https://github.com/sorobedio/DNNWG) |
| Diffusion | TINA | prompt | reimplemented from the paper |
| Diffusion | LoRAGen | prompt | [tsinghua-fib-lab/LoRAGen](https://github.com/tsinghua-fib-lab/LoRAGen) |
| Hypernetwork | SANE | none | [HSG-AIML/SANE](https://github.com/HSG-AIML/SANE) |
| Hypernetwork | HyperTransformer | data samples | reimplemented in PyTorch from the paper and the [official code](https://github.com/google-research/google-research/tree/master/hypertransformer) |
| Hypernetwork | DnD | prompt | [jerryliang24/Drag-and-Drop-LLMs](https://github.com/jerryliang24/Drag-and-Drop-LLMs) |
| Hypernetwork | T2L | prompt | [SakanaAI/text-to-lora](https://github.com/SakanaAI/text-to-lora) |
| LLM-conditioned | NeuroGen | prompt + data samples | — |
| LLM-conditioned | **LPG (ours)** | prompt | this repository |

## LPG

`lpg/` contains our baseline, LLM-instructed Parameter Generation. Stage 1 trains a VAE over
structure-aware weight tokens. Stage 2 trains a lightweight MLP projector that maps the prompt
embedding of a frozen LLM (Qwen3-VL-8B-Instruct) to a Gaussian in the VAE latent space. At
inference, a latent is sampled from the predicted Gaussian and decoded into parameters.

```
lpg/                  normalization, tokenization, positional embedding, token VAE, projector, inference
scripts/              train_stage1.py, train_stage2.py, generate.py, aggregate.py
examples/             one task module per pair (template: cifar10_mobilenetv3.py)
```

Run the full pipeline on CIFAR-10 / MobileNetV3-Large. Download one checkpoint pool and the
prompts of the pair from the benchmark dataset first:

```bash
export LPG_CIFAR10_MOBILENETV3_CKPT_DIR=/path/to/ckpt/image_classification/mobilenetlarge__cifar10/mobilenetl_018
export LPG_CIFAR10_MOBILENETV3_PROMPTS=/path/to/prompt/image_classification/mobilenetlarge__cifar10.json
export LPG_DATA_ROOT=./data
bash pipeline_cifar10_mobilenetv3.sh 0
```

The pipeline trains the generator with five seeds. For each seed it samples ten parameter sets
from the held-out test prompts, evaluates them on the full CIFAR-10 test set, and reports the
mean and standard deviation over the 50 evaluations.

## License

The code in this repository is released under the [MIT License](LICENSE). The benchmark dataset
is released under the [CC BY 4.0 License](https://creativecommons.org/licenses/by/4.0/). 

## Questions and Feedback

For questions about the benchmark or the code, please open an issue or contact
[chl0045@auburn.edu](mailto:chl0045@auburn.edu).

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
