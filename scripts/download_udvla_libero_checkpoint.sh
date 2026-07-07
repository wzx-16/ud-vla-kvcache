#!/usr/bin/env bash
set -euo pipefail

repo="chenpyyy/UD-VLA_LIBERO"
out="${1:-/root/shared-nvme/pretrained_models/UD-VLA_LIBERO}"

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
  url="https://huggingface.co/${repo}/resolve/main/${f}?download=true"
  local_file="${out}/${f}"
  local_size=0
  if [[ -f "${local_file}" ]]; then
    local_size="$(stat -c%s "${local_file}")"
  fi

  case "${f}" in
    model-*.safetensors)
      ;;
    *)
      if [[ -s "${local_file}" ]]; then
        echo "[$(date '+%F %T')] skipping ${f}; already present (${local_size} bytes)"
        continue
      fi
      ;;
  esac

  echo "[$(date '+%F %T')] downloading ${f}"
  if [[ "${local_size}" -gt 0 ]]; then
    echo "[$(date '+%F %T')] restarting ${f} from byte 0; HTTP range resume is unreliable for this repo"
  fi

  curl -fL --retry 30 --retry-delay 5 --retry-all-errors \
    --speed-limit 1024 --speed-time 300 \
    "${url}" \
    -o "${local_file}"
  ls -lh "${local_file}"
done

echo "[$(date '+%F %T')] finished downloading ${repo} to ${out}"
