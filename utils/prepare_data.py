#!/usr/bin/env python
"""Prepare assistant-only, fixed-length packed SFT data for RWKV-7.

Output row::

    {
        "input_ids": [PACK_LEN],
        "labels":    [PACK_LEN],   # unshifted assistant labels; -100 elsewhere
        "seq_lens":  [N],          # lengths of the packed segments
    }

The model performs the causal shift and uses ``seq_lens`` to mask the last
token of each segment.  Do not pre-shift labels here.

Prompt styles
-------------
``chatml``
    Self-contained ChatML/Qwen rendering with assistant-only spans.
``bot``
    Native RWKV-7 ``✿`` format, rendered by the built-in formatter when the
    row has no tool calls; tool rows fall back to the model template.
``function_calling``
    Rendered by the converted model's ``chat_template.jinja`` through
    ``tokenizer.apply_chat_template(..., rwkv_prompt_template="function_calling")``.
    This is the only style that renders tool definitions.

When ``--prompt-style`` is omitted, rows with tools / tool messages use
``function_calling`` and all other rows use ``bot``.  A tokenizer whose
template is not the native RWKV template (for example a ChatML checkpoint) is
detected and uses ``chatml``.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from transformers import AutoTokenizer

_UTILS = Path(__file__).resolve().parent
if str(_UTILS) not in sys.path:
    sys.path.insert(0, str(_UTILS))

from chat_format import encode_sft  # noqa: E402
from packing import pack_examples  # noqa: E402


def load_rows(args):
    if args.toolace:
        from datasets import load_dataset

        split = "train"
        if args.max_samples:
            split = f"train[:{args.max_samples}]"
        ds = load_dataset("Team-ACE/ToolACE", split=split)
        for row in ds:
            conv = row["conversations"]
            if isinstance(conv, str):
                conv = json.loads(conv)
            messages = []
            system = (row.get("system") or "").strip()
            if system:
                messages.append({"role": "system", "content": system})
            for message in conv:
                role = {"human": "user", "gpt": "assistant"}.get(
                    message["from"], message["from"])
                messages.append({"role": role, "content": message["value"]})
            yield messages, None
        return

    with open(args.input, encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            if args.max_samples and index >= args.max_samples:
                break
            row = json.loads(line)
            messages = row["messages"]
            tools = row.get("tools")
            if isinstance(tools, str):
                tools = json.loads(tools)
            yield messages, tools


def has_tool_use(messages, tools) -> bool:
    if tools:
        return True
    return any(
        message.get("role") == "tool" or message.get("tool_calls")
        for message in messages
    )


def encode_with_template(tokenizer, messages, tools, prompt_style):
    """Render with the model's own Jinja template and build an assistant mask.

    The template is rendered once per message.  For an assistant turn the
    prompt is rendered with ``add_generation_prompt=True`` and the trailing
    think marker is removed, so the supervised span starts at the answer
    instead of including the turn header (``Bot✿`` / ``### Assistant``).

    The template must also be token-prefix-stable when a message is appended;
    a template that is not raises a clear error instead of silently
    mislabelling tokens.
    """
    marker = {
        "bot": "Bot✿",
        "function_calling": "### Assistant",
    }[prompt_style]

    bos = tokenizer.bos_token_id
    ids = [bos] if bos is not None else []
    labels = [-100] * len(ids)
    previous_ids: list[int] = []
    template_kwargs = {"tools": tools} if tools else {}

    for index, message in enumerate(messages):
        current_text = tokenizer.apply_chat_template(
            messages[: index + 1],
            tokenize=False,
            add_generation_prompt=False,
            rwkv_prompt_template=prompt_style,
            **template_kwargs,
        )
        current_ids = tokenizer(current_text, add_special_tokens=False).input_ids
        if current_ids[: len(previous_ids)] != previous_ids:
            raise RuntimeError(
                "chat template is not token-prefix-stable; cannot build "
                "assistant masks incrementally"
            )

        if message.get("role") == "assistant":
            if index:
                prompt_text = tokenizer.apply_chat_template(
                    messages[:index],
                    tokenize=False,
                    add_generation_prompt=True,
                    rwkv_prompt_template=prompt_style,
                    **template_kwargs,
                )
            else:
                prompt_text = marker
            cut = prompt_text.rfind(marker)
            if cut < 0:
                raise RuntimeError(
                    f"cannot locate {marker!r} in the rendered prompt")
            prompt_text = prompt_text[: cut + len(marker)]
            prompt_ids = tokenizer(
                prompt_text, add_special_tokens=False).input_ids
            if current_ids[: len(prompt_ids)] != prompt_ids:
                raise RuntimeError(
                    "chat template is not token-prefix-stable at an assistant "
                    "boundary; cannot build the assistant mask")
            new_ids = current_ids[len(previous_ids):]
            supervised = current_ids[len(prompt_ids):]
            header_len = len(new_ids) - len(supervised)
            ids.extend(new_ids)
            labels.extend([-100] * header_len)
            labels.extend(supervised)
        else:
            new_ids = current_ids[len(previous_ids):]
            ids.extend(new_ids)
            labels.extend([-100] * len(new_ids))
        previous_ids = current_ids

    return ids, labels


def encode_example(tokenizer, messages, tools, prompt_style, think_mode="auto"):
    """Return (ids, assistant_labels) without truncation or packing."""
    if prompt_style == "chatml":
        if tools:
            raise ValueError(
                "the ChatML formatter does not render a top-level `tools` "
                "schema; put the schema in the system prompt, or use the "
                "function_calling style")
        return encode_sft(
            tokenizer, messages, style="chatml", think=think_mode
        )
    if prompt_style == "bot" and has_tool_use(messages, tools):
        # The native template switches to its function-calling rendering as
        # soon as tools are present; use the matching marker.
        prompt_style = "function_calling"
    if prompt_style == "bot" and not has_tool_use(messages, tools):
        think = "closed" if think_mode == "auto" else think_mode
        return encode_sft(tokenizer, messages, style="bot", think=think)
    if prompt_style not in ("bot", "function_calling"):
        raise ValueError(f"unknown prompt style: {prompt_style!r}")
    return encode_with_template(tokenizer, messages, tools, prompt_style)


_WORKER = {}


def _init_worker(model, style, think_mode):
    _WORKER["tok"] = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    _WORKER["style"] = style
    _WORKER["think"] = think_mode


def choose_style(style, messages, tools):
    if style:
        return style
    return "function_calling" if has_tool_use(messages, tools) else "bot"


def _encode_one(item):
    messages, tools = item
    style = choose_style(_WORKER["style"], messages, tools)
    try:
        return encode_example(
            _WORKER["tok"], messages, tools, style, _WORKER["think"]
        )
    except (RuntimeError, ValueError, KeyError, TypeError):
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Pack assistant-only SFT data for RWKV-7.")
    parser.add_argument("--model", required=True,
                        help="converted RWKV-7 HF directory (tokenizer source)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", default=None,
                        help="JSONL file with a `messages` field on every line")
    source.add_argument("--toolace", action="store_true",
                        help="use the Team-ACE/ToolACE dataset")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="cap the number of source rows (0 = no limit)")
    parser.add_argument("--pack-len", type=int, default=4096,
                        help="tokens per packed row")
    parser.add_argument("--val-samples", type=int, default=100,
                        help="number of examples held out for validation")
    parser.add_argument(
        "--min-assistant-tokens",
        type=int,
        default=0,
        help="drop examples with fewer supervised assistant tokens",
    )
    parser.add_argument("--output-dir", required=True,
                        help="directory for train.jsonl / val.jsonl")
    parser.add_argument(
        "--prompt-style",
        default=None,
        choices=["bot", "function_calling", "chatml"],
        help="rendering style; default: chatml when the tokenizer template is "
             "not the native RWKV template, function_calling for tool rows, "
             "otherwise bot",
    )
    parser.add_argument(
        "--think-mode",
        default="auto",
        choices=["none", "auto", "closed", "open"],
        help="ChatML/bot reasoning tags: none = never tag, auto = tag rows "
             "that carry a `reasoning` field (ChatML) or use the closed block "
             "(bot), closed = empty block, open = always block",
    )
    parser.add_argument("--workers", type=int, default=1,
                        help="tokenizer worker processes (0/1 = in-process)")
    parser.add_argument("--seed", type=int, default=0,
                        help="shuffle seed for the train/val split")
    args = parser.parse_args()
    if args.pack_len <= 0:
        parser.error("--pack-len must be positive")
    if args.val_samples < 0:
        parser.error("--val-samples must be non-negative")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True
    )
    if (args.prompt_style is None
            and "rwkv_prompt_template" not in (tokenizer.chat_template or "")):
        # A ChatML checkpoint's template has no RWKV style selector.  Using
        # chatml automatically avoids silently rendering the wrong format.
        args.prompt_style = "chatml"
        print("note: tokenizer template is not the native RWKV template; "
              "using --prompt-style chatml", file=sys.stderr)
    # A ChatML checkpoint ships pad = <|endoftext|> (id 0) and eos =
    # <|im_end|>.  Do not overwrite pad with eos: it breaks batched inference
    # later.  Only fall back when the tokenizer has no pad token at all.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = 0

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = list(load_rows(args))
    if not rows:
        raise SystemExit("no source rows found")

    examples = []
    skipped = 0
    if args.workers > 1:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.model, args.prompt_style, args.think_mode),
        ) as pool:
            for result in pool.map(_encode_one, rows, chunksize=64):
                if result is None:
                    skipped += 1
                    continue
                ids, labels = result
                supervised = sum(label != -100 for label in labels)
                if supervised == 0 or supervised < args.min_assistant_tokens:
                    skipped += 1
                    continue
                examples.append((ids, labels))
    else:
        for messages, tools in rows:
            style = choose_style(args.prompt_style, messages, tools)
            try:
                ids, labels = encode_example(
                    tokenizer, messages, tools, style, args.think_mode
                )
            except (RuntimeError, ValueError, KeyError, TypeError) as exc:
                print(f"skip example: {exc}", file=sys.stderr)
                skipped += 1
                continue
            supervised = sum(label != -100 for label in labels)
            if supervised == 0 or supervised < args.min_assistant_tokens:
                skipped += 1
                continue
            examples.append((ids, labels))

    if len(examples) <= args.val_samples:
        raise SystemExit(
            f"only {len(examples)} usable examples; lower --val-samples"
        )

    rng = random.Random(args.seed)
    rng.shuffle(examples)
    val_examples = examples[: args.val_samples]
    train_examples = examples[args.val_samples:]

    for name, part in (("train", train_examples), ("val", val_examples)):
        packed = pack_examples(part, args.pack_len, pad_id=pad_id)
        path = output_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in packed:
                handle.write(json.dumps(row) + "\n")
        docs = [len(row["seq_lens"]) for row in packed]
        print(
            f"{name}: {len(part)} examples -> {len(packed)} packs "
            f"({min(docs) if docs else 0}-{max(docs) if docs else 0} "
            f"segments/pack), {path}"
        )
    print(f"skipped: {skipped} rows; seed: {args.seed}")


if __name__ == "__main__":
    main()
