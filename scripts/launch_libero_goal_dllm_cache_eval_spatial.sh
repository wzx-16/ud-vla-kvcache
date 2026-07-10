#!/usr/bin/env bash
# Note: intentionally not using `set -u`; conda's activate/deactivate scripts
# reference unbound variables (e.g. CONDA_BACKUP_CXX) and would abort otherwise.
set -eo pipefail

# LIBERO-goal evaluation for EmuVLAModel_i_ia_dis_2phase_decoupled_capped
# with dLLM-Cache enabled in the phase-2 joint image+action denoising stage.

CONDA_SH="/root/miniconda3/etc/profile.d/conda.sh"
ENV_NAME="udvla-calvin"
PROJECT_ROOT="/root/autodl-tmp/projects/ud-vla-kvcache"
ROBOVLMS_ROOT="${PROJECT_ROOT}/reference/RoboVLMs"
PRETRAIN="${PROJECT_ROOT}/pretrain"

GPU="${GPU:-0}"
REFRESH_INTERVAL="${REFRESH_INTERVAL:-4}"
# USE_DLLM=1 -> enable dLLM-Cache (default); USE_DLLM=0 -> baseline joint denoise.
USE_DLLM="${USE_DLLM:-1}"
TRANSFER_RATIO="${TRANSFER_RATIO:-0.25}"
TAG="dllm_int${REFRESH_INTERVAL}_tr${TRANSFER_RATIO}"
DLLM_ARGS=(--use_dllm_cache --dllm_refresh_interval "${REFRESH_INTERVAL}" --dllm_transfer_ratio "${TRANSFER_RATIO}")
if [[ "${USE_DLLM}" != "1" ]]; then
  TAG="baseline"
  DLLM_ARGS=()
fi
STAMP="$(date +%Y%m%d_%H%M%S)"
CACHE_ROOT="${ROBOVLMS_ROOT}/results/libero_eval_${TAG}_spatial/eval_${STAMP}"
LOG_FILE="${CACHE_ROOT}/run.log"

mkdir -p "${CACHE_ROOT}"

source "${CONDA_SH}"
set +u
conda activate "${ENV_NAME}"

cd "${ROBOVLMS_ROOT}"

export CUDA_VISIBLE_DEVICES="${GPU}"
export EGL_VISIBLE_DEVICES="${GPU}"
export MUJOCO_EGL_DEVICE_ID="${GPU}"
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
# The 8B model is a tight fit on a 24 GB card. `expandable_segments` is NOT
# supported on this platform (silently ignored), so use `max_split_size_mb` to
# stop the allocator from splitting large freed blocks; this keeps a big enough
# contiguous block available for the transient float32 logits allocation during
# joint denoise steps and avoids the marginal OOM.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
# The `libero` editable install in this env has an empty finder mapping, so add
# the LIBERO source tree to PYTHONPATH explicitly.
export LIBERO_ROOT="${LIBERO_ROOT:-/root/autodl-tmp/projects/UD-VLA/reference/LIBERO}"
export PYTHONPATH="${LIBERO_ROOT}:${PYTHONPATH:-}"
export NUMBA_DISABLE_JIT=1
export MPLCONFIGDIR="/tmp/matplotlib-udvla-calvin"

mkdir -p "${MPLCONFIGDIR}"

{
  echo "===== LIBERO dLLM-cache eval started $(date -Is) ====="
  echo "host: $(hostname)"
  echo "conda env: ${CONDA_DEFAULT_ENV}"
  echo "gpu: ${GPU}  refresh_interval: ${REFRESH_INTERVAL}"
  echo "cache_root: ${CACHE_ROOT}"
} 2>&1 | tee -a "${LOG_FILE}"

torchrun --nproc_per_node=1 \
  --master_addr=localhost \
  --master_port="29${GPU}11" \
  eval/libero/evaluate_libero_emu_ddp.py \
  --emu_hub "${PRETRAIN}/UD-VLA_LIBERO" \
  --vq_hub "${PRETRAIN}/Emu3-Stage1" \
  --vision_hub "${PRETRAIN}/Emu3-VisionTokenizer" \
  --no_nccl \
  --no_action_ensemble \
  --task_suite_name libero_spatial \
  --dis_i2a_2phase_decoupled_capped \
  --steps 72 \
  --image_steps_phase1 32 \
  --image_cap_ratio 1 \
  "${DLLM_ARGS[@]}" \
  --cache_root "${CACHE_ROOT}" \
  --action_tokenizer "${PRETRAIN}/fast_libero_all_t10_s50" \
  "$@" \
  2>&1 | tee -a "${LOG_FILE}"
