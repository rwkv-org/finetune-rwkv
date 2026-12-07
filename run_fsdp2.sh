#!/usr/bin/env bash
# Packed RWKV-7 SFT with Accelerate FSDP2.
#
#   MODEL=/path/to/converted-rwkv7-hf NUM_PROCESSES=8 ./run_fsdp2.sh \
#       --train-file data/packed/train.jsonl \
#       --val-file  data/packed/val.jsonl \
#       --output-dir outputs/sft \
#       --max-steps 1000 --pack-len 4096 --lora-r 16
#
# MODEL must point at a converted RWKV-7 HF directory.  All remaining arguments
# are passed through to train/train_packed.py.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${VENV:-}" ]]; then
  PY="${VENV}/bin/python"
else
  PY="${PYTHON:-python3}"
fi

: "${MODEL:?set MODEL=/path/to/converted-rwkv7-hf}"

NUM_PROCESSES="${NUM_PROCESSES:-1}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
FSDP_WRAP_CLS="${FSDP_WRAP_CLS:-RWKV7Block}"
FSDP_RESHARD="${FSDP_RESHARD:-true}"
FSDP_STATE_DICT="${FSDP_STATE_DICT:-FULL_STATE_DICT}"

export TOKENIZERS_PARALLELISM=false
export RWKV7_KERNEL_BACKEND="${RWKV7_KERNEL_BACKEND:-fla}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec "${PY}" -m accelerate.commands.launch \
  --use_fsdp \
  --fsdp_version 2 \
  --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP \
  --fsdp_transformer_layer_cls_to_wrap "${FSDP_WRAP_CLS}" \
  --fsdp_reshard_after_forward "${FSDP_RESHARD}" \
  --fsdp_state_dict_type "${FSDP_STATE_DICT}" \
  --fsdp_cpu_ram_efficient_loading false \
  --fsdp_use_orig_params true \
  --mixed_precision "${MIXED_PRECISION}" \
  --num_processes "${NUM_PROCESSES}" \
  "${ROOT}/train/train_packed.py" \
  --model "${MODEL}" \
  "$@"
