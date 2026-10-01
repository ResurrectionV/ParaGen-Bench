#!/usr/bin/env bash
# End-to-end LPG pipeline on CIFAR-10 / MobileNetV3-Large.
#
#   1. Stage-1: train TokenVAE on the 50 collect ckpts
#   2. Stage-2: train Projector(prompt → μ)
#   3. Generate: sample N state_dicts (Stage-1 only AND Stage-1+Stage-2)
#                and evaluate each on the CIFAR-10 val set
#
# Run from the repository root:
#     bash pipeline_cifar10_mobilenetv3.sh [GPU_ID]
#
# Default GPU = 0. Override per-stage knobs with env vars (EPOCHS, BS, ...).
set -euo pipefail

GPU="${1:-0}"
EXAMPLE="cifar10_mobilenetv3"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="${ROOT}/runs/${EXAMPLE}"
PY="${PY:-python}"

EPOCHS_S1="${EPOCHS_S1:-200}"
EPOCHS_S2="${EPOCHS_S2:-50}"
BS="${BS:-4}"
DLATENT="${DLATENT:-256}"
DPT="${DPT:-1024}"
N_SAMPLES="${N_SAMPLES:-8}"

mkdir -p "${RUN_DIR}/stage1" "${RUN_DIR}/stage2" \
         "${RUN_DIR}/eval_stage1_only" "${RUN_DIR}/eval_stage2"

echo "==[1/3]== Stage-1 (TokenVAE) on GPU ${GPU} → ${RUN_DIR}/stage1"
CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 "${PY}" "${ROOT}/scripts/train_stage1.py" \
    --example "${EXAMPLE}" \
    --out_dir "${RUN_DIR}/stage1" \
    --epochs  "${EPOCHS_S1}" --batch_size "${BS}" \
    --dim_per_token "${DPT}" --d_latent "${DLATENT}" \
    2>&1 | tee "${RUN_DIR}/stage1/train.log"

echo "==[2/3]== Stage-2 (Projector) → ${RUN_DIR}/stage2"
CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 "${PY}" "${ROOT}/scripts/train_stage2.py" \
    --example "${EXAMPLE}" \
    --vae_ckpt "${RUN_DIR}/stage1/vae_last.pt" \
    --out_dir  "${RUN_DIR}/stage2" \
    --epochs   "${EPOCHS_S2}" \
    2>&1 | tee "${RUN_DIR}/stage2/train.log"

echo "==[3a/3]== Generate (Stage-1 only, prior sampling) → ${RUN_DIR}/eval_stage1_only"
CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 "${PY}" "${ROOT}/scripts/generate.py" \
    --example "${EXAMPLE}" \
    --vae_ckpt "${RUN_DIR}/stage1/vae_last.pt" \
    --out_dir  "${RUN_DIR}/eval_stage1_only" \
    --n_samples "${N_SAMPLES}" \
    2>&1 | tee "${RUN_DIR}/eval_stage1_only/eval.log"

echo "==[3b/3]== Generate (Stage-1 + Stage-2, prompt-conditioned) → ${RUN_DIR}/eval_stage2"
CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 "${PY}" "${ROOT}/scripts/generate.py" \
    --example "${EXAMPLE}" \
    --vae_ckpt  "${RUN_DIR}/stage1/vae_last.pt" \
    --proj_ckpt "${RUN_DIR}/stage2/projector.pt" \
    --out_dir   "${RUN_DIR}/eval_stage2" \
    --n_samples "${N_SAMPLES}" --prompts paraphrase_8 --mem_noise 0.05 \
    2>&1 | tee "${RUN_DIR}/eval_stage2/eval.log"

echo ""
echo "==> done. summaries:"
echo "    ${RUN_DIR}/eval_stage1_only/summary.json"
echo "    ${RUN_DIR}/eval_stage2/summary.json"
