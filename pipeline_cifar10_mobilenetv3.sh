#!/usr/bin/env bash
# End-to-end LPG pipeline on CIFAR-10 / MobileNetV3-Large.
#
# For each seed:
#   1. Stage 1: train the TokenVAE on the checkpoint pool
#   2. Stage 2: train the projector on the training prompts
#   3. Generate N parameter sets from the held-out test prompts and evaluate each
#      on the CIFAR-10 test set
# Then report mean and standard deviation over all seeds and samples.
#
# Run from the repository root:
#     bash pipeline_cifar10_mobilenetv3.sh [GPU_ID]
#
# Defaults follow the paper: 5 seeds x 10 samples. Override with env vars
# (SEEDS, N_SAMPLES, EPOCHS_S1, ...).
set -euo pipefail

GPU="${1:-0}"
EXAMPLE="cifar10_mobilenetv3"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="${ROOT}/runs/${EXAMPLE}"
PY="${PY:-python}"

SEEDS="${SEEDS:-0 1 2 3 4}"
N_SAMPLES="${N_SAMPLES:-10}"
EPOCHS_S1="${EPOCHS_S1:-300}"
EPOCHS_S2="${EPOCHS_S2:-50}"

export CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1

for SEED in ${SEEDS}; do
    OUT="${RUN_DIR}/seed${SEED}"
    mkdir -p "${OUT}/stage1" "${OUT}/stage2" "${OUT}/eval"

    echo "== seed ${SEED}: Stage 1 (TokenVAE)"
    "${PY}" "${ROOT}/scripts/train_stage1.py" \
        --example "${EXAMPLE}" --seed "${SEED}" \
        --out_dir "${OUT}/stage1" --epochs "${EPOCHS_S1}" \
        2>&1 | tee "${OUT}/stage1/train.log"

    echo "== seed ${SEED}: Stage 2 (projector)"
    "${PY}" "${ROOT}/scripts/train_stage2.py" \
        --example "${EXAMPLE}" --seed "${SEED}" \
        --vae_ckpt "${OUT}/stage1/vae_last.pt" \
        --out_dir  "${OUT}/stage2" --epochs "${EPOCHS_S2}" \
        2>&1 | tee "${OUT}/stage2/train.log"

    echo "== seed ${SEED}: generate and evaluate"
    "${PY}" "${ROOT}/scripts/generate.py" \
        --example "${EXAMPLE}" --seed "${SEED}" \
        --vae_ckpt  "${OUT}/stage1/vae_last.pt" \
        --proj_ckpt "${OUT}/stage2/projector.pt" \
        --out_dir   "${OUT}/eval" \
        --n_samples "${N_SAMPLES}" --prompts test \
        2>&1 | tee "${OUT}/eval/eval.log"
done

"${PY}" "${ROOT}/scripts/aggregate.py" "${RUN_DIR}"
