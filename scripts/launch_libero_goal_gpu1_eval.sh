#!/usr/bin/env bash
set -euo pipefail

CONDA_SH="/base/mambaforge/etc/profile.d/conda.sh"
ENV_NAME="udvla-libero"
ROBOVLMS_ROOT="/root/shared-nvme/projects/ud-vla-fix-attn/reference/RoboVLMs"
CACHE_ROOT="/root/shared-nvme/projects/ud-vla-kvcache/reference/RoboVLMs/results/libero_eval_kvcache_v4_goal_gpu1/eval_20260705"
LOG_FILE="${CACHE_ROOT}/run.log"

mkdir -p "${CACHE_ROOT}"

source "${CONDA_SH}"
conda activate "${ENV_NAME}"

cd "${ROBOVLMS_ROOT}"

export CUDA_VISIBLE_DEVICES=1
export EGL_VISIBLE_DEVICES=1
export MUJOCO_EGL_DEVICE_ID=1
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export NUMBA_DISABLE_JIT=1
export MPLCONFIGDIR="/tmp/matplotlib-udvla-libero"

mkdir -p "${MPLCONFIGDIR}"

{
  echo "===== LIBERO eval started $(date -Is) ====="
  echo "host: $(hostname)"
  echo "conda env: ${CONDA_DEFAULT_ENV}"
  echo "python: $(command -v python)"
  python --version
  echo "cache_root: ${CACHE_ROOT}"
} 2>&1 | tee -a "${LOG_FILE}"

torchrun --nproc_per_node=1 \
  --master_addr=localhost \
  --master_port=29611 \
  eval/libero/evaluate_libero_emu_ddp.py \
  --emu_hub /root/shared-nvme/pretrained_models/UD-VLA_LIBERO \
  --vq_hub /root/shared-nvme/pretrained_models/Emu3-Stage1 \
  --vision_hub /root/shared-nvme/pretrained_models/Emu3-VisionTokenizer \
  --no_nccl \
  --no_action_ensemble \
  --task_suite_name libero_goal \
  --dis_i2a_2phase_decoupled_capped \
  --steps 72 \
  --image_steps_phase1 32 \
  --image_cap_ratio 0.5 \
  --cache_root "${CACHE_ROOT}" \
  --action_tokenizer /root/shared-nvme/projects/ud-vla-kvcache/pretrain/fast_libero_all_t10_s50 \
  2>&1 | tee -a "${LOG_FILE}"
