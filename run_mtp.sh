#!/usr/bin/env bash
# Train a frozen-base LightMTP draft head (single process).
#
#   MODEL=/path/to/converted-rwkv7-hf \
#   TRAIN=data/packed/train.jsonl VAL=data/packed/val.jsonl \
#   ./run_mtp.sh --max-steps 1000 --depth 4 --lr 6e-4
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${VENV:-}" ]]; then
  PY="${VENV}/bin/python"
else
  PY="${PYTHON:-python3}"
fi

: "${MODEL:?set MODEL=/path/to/converted-rwkv7-hf}"
: "${TRAIN:?set TRAIN=data/packed/train.jsonl}"
OUTPUT="${OUTPUT:-${ROOT}/outputs/mtp}"
export RWKV7_KERNEL_BACKEND="${RWKV7_KERNEL_BACKEND:-fla}"

if [[ ! -f "${TRAIN}" ]]; then
  echo "TRAIN does not exist: ${TRAIN}" >&2
  exit 1
fi

args=(--model "${MODEL}" --train-file "${TRAIN}" --output-dir "${OUTPUT}")
if [[ -n "${VAL:-}" ]]; then
  if [[ ! -f "${VAL}" ]]; then
    echo "VAL does not exist: ${VAL}" >&2
    exit 1
  fi
  args+=(--val-file "${VAL}")
fi

exec "${PY}" "${ROOT}/train_mtp.py" "${args[@]}" "$@"
