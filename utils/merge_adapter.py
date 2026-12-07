#!/usr/bin/env python
"""Merge a LoRA adapter (with modules_to_save emb/head) into a standalone dir.

    python utils/merge_adapter.py --base /path/to/base-hf \
        --adapter /path/to/run/checkpoint-1000 \
        --out /path/to/merged

The output is a normal converted RWKV-7 HF directory: config.json,
safetensors, the custom model/tokenizer code and the chat template.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

CODE_FILES = [
    "__init__.py", "modeling_rwkv7.py", "configuration_rwkv7.py",
    "kernel.py", "rwkv7_kernels.py", "hf_rwkv_tokenizer.py", "rwkv_vocab.txt",
    "rwkv_vocab_v20230424.txt",
]
TEMPLATE_FILES = [
    "chat_template.jinja", "generation_config.json",
    "special_tokens_map.json", "added_tokens.json",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-shard-size", default="5GB")
    args = parser.parse_args()

    base, out = Path(args.base), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(
        base, trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(out, safe_serialization=True,
                          max_shard_size=args.max_shard_size)

    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    tok.save_pretrained(out)
    for name in CODE_FILES:
        src = base / name
        if src.exists():
            shutil.copy2(src, out / name)
    for name in TEMPLATE_FILES:
        src = base / name
        if src.exists():
            shutil.copy2(src, out / name)
    print("MERGED_OK", out)


if __name__ == "__main__":
    main()
