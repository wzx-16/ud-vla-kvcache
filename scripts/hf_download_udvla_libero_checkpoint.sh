#!/usr/bin/env bash
set -euo pipefail

repo="chenpyyy/UD-VLA_LIBERO"
out="${1:-/root/shared-nvme/pretrained_models/UD-VLA_LIBERO}"
hf_bin="${HF_BIN:-/root/.local/bin/hf}"

mkdir -p "${out}"

files=(
  ".gitattributes"
  "README.md"
  "config.json"
  "emu3.tiktoken"
  "emu3_vision_tokens.txt"
  "generation_config.json"
  "latest"
  "model.safetensors.index.json"
  "special_tokens_map.json"
  "tokenizer_config.json"
  "zero_to_fp32.py"
  "scheduler.pt"
  "rng_state_0.pth"
  "rng_state_1.pth"
  "rng_state_2.pth"
  "rng_state_3.pth"
  "trainer_state.json"
  "training_args.bin"
  "model-00001-of-00004.safetensors"
  "model-00002-of-00004.safetensors"
  "model-00003-of-00004.safetensors"
  "model-00004-of-00004.safetensors"
)

for f in "${files[@]}"; do
  case "${f}" in
    model-*.safetensors)
      force_args=(--force-download)
      ;;
    *)
      if [[ -s "${out}/${f}" ]]; then
        echo "[$(date '+%F %T')] skipping ${f}; already present"
        continue
      fi
      force_args=()
      ;;
  esac

  echo "[$(date '+%F %T')] hf download ${f}"
  "${hf_bin}" download "${repo}" "${f}" \
    --local-dir "${out}" \
    "${force_args[@]}" \
    --max-workers 1 \
    --format human
  ls -lh "${out}/${f}"
done

echo "[$(date '+%F %T')] finished downloading ${repo} to ${out}"
