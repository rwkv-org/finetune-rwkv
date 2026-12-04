#!/usr/bin/env bash
# Train a frozen-base LightMTP draft head (single process).
#
# Packed SFT JSONL:
#   MODEL=/path/to/converted-rwkv7-hf \
#   TRAIN=data/packed/train.jsonl VAL=data/packed/val.jsonl \
#   ./run_mtp.sh --max-steps 1000 --depth 4 --lr 6e-4
#
# Raw Megatron binidx:
#   MODEL=/path/to/converted-rwkv7-hf TRAIN_BIN=/path/to/binidx/train \
#   ./run_mtp.sh --ctx-len 2048 --max-steps 1000
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${VENV:-}" ]]; then
  PY="${VENV}/bin/python"
else
  PY="${PYTHON:-python3}"
fi

: "${MODEL:?set MODEL=/path/to/converted-rwkv7-hf}"
OUTPUT="${OUTPUT:-${ROOT}/outputs/mtp}"
CTX_LEN="${CTX_LEN:-}"
LIMIT_DOCS="${LIMIT_DOCS:-0}"
export RWKV7_KERNEL_BACKEND="${RWKV7_KERNEL_BACKEND:-fla}"

args=(--model "${MODEL}" --output-dir "${OUTPUT}")

if [[ -n "${TRAIN_BIN:-}" ]]; then
  args+=(--train-bin "${TRAIN_BIN}")
  if [[ -n "${CTX_LEN}" ]]; then
    args+=(--ctx-len "${CTX_LEN}")
  fi
  if [[ "${LIMIT_DOCS}" != "0" ]]; then
    args+=(--limit-docs "${LIMIT_DOCS}")
  fi
  if [[ -n "${VAL_BIN:-}" ]]; then
    args+=(--val-bin "${VAL_BIN}")
  fi
elif [[ -n "${TRAIN:-}" ]]; then
  args+=(--train-file "${TRAIN}")
  if [[ -n "${VAL:-}" ]]; then
    if [[ ! -f "${VAL}" ]]; then
      echo "VAL does not exist: ${VAL}" >&2
      exit 1
    fi
    args+=(--val-file "${VAL}")
  fi
else
  echo "set TRAIN (packed JSONL) or TRAIN_BIN (Megatron .bin/.idx prefix)" >&2
  exit 1
fi

exec "${PY}" "${ROOT}/train_mtp.py" "${args[@]}" "$@"
