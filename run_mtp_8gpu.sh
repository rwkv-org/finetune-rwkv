#!/usr/bin/env bash
# Multi-GPU Accelerate launcher for train_mtp.py.
#
#   NUM_PROCESSES=8 ./run_mtp_8gpu.sh \
#       --model /path/to/converted-rwkv7-hf \
#       --train-bin /path/to/binidx/train --ctx-len 2048 \
#       --output-dir outputs/mtp-8gpu \
#       --depth 4 --lr 6e-4 --warmup 47 --loss-gamma 4.0 \
#       --grad-accum 32 --max-steps 1000
#
# All arguments are passed straight to train_mtp.py; only the distributed
# launch settings are defined here.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${VENV:-}" ]]; then
  PY="${VENV}/bin/python"
else
  PY="${PYTHON:-python3}"
fi

NUM_PROCESSES="${NUM_PROCESSES:-8}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
export RWKV7_KERNEL_BACKEND="${RWKV7_KERNEL_BACKEND:-fla}"

exec "${PY}" -m accelerate.commands.launch \
  --num_processes "${NUM_PROCESSES}" \
  --num_machines 1 \
  --mixed_precision "${MIXED_PRECISION}" \
  "${ROOT}/train_mtp.py" \
  "$@"
