#!/usr/bin/env python
"""Configurable data pipeline: raw conversations -> train/val/test packed files.

Stages
------
1. read one or more JSONL / JSON / Parquet sources;
2. normalize rows to a ``messages`` schema (or prompt/response,
   instruction/output);
3. filter bad or trivial rows and optionally de-duplicate;
4. assign a deterministic train/val/test split by content hash;
5. render the chosen chat format and build assistant-only labels;
6. pack to ``pack_len`` with ``seq_lens``;
7. write JSONL or Parquet plus a resolved config and statistics.

Everything is source- and recipe-independent: dataset paths, field names,
splits, filters, format and packing are configuration values.  There are no
preset mixtures or model names in this file.

Example
-------
    python utils/data_pipeline.py \
      --tokenizer /path/to/converted-rwkv7-hf \
      --input data/sample_messages.jsonl \
      --output-dir data/packed_sample \
      --pack-len 512 --val-ratio 0.25

or with a config file:

    python utils/data_pipeline.py --config configs/data_pipeline.example.json
"""
from __future__ import annotations

import argparse
import copy
import glob
import gzip
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from transformers import AutoTokenizer

_UTILS = Path(__file__).resolve().parent
if str(_UTILS) not in sys.path:
    sys.path.insert(0, str(_UTILS))

from packing import iter_packs  # noqa: E402
from prepare_data import choose_style, encode_example  # noqa: E402


DEFAULTS = {
    "tokenizer": None,
    "sources": [],
    "output_dir": "data/processed",
    "output_format": "jsonl",
    "pack_len": 4096,
    "val_ratio": 0.02,
    "test_ratio": 0.0,
    "seed": 42,
    "prompt_style": "auto",
    "think_mode": "auto",
    "workers": 1,
    "max_samples": 0,
    "filters": {
        "min_messages": 2,
        "min_chars": 1,
        "max_chars": 200000,
        "min_assistant_tokens": 1,
        "dedup": True,
        "drop_empty_assistant": True,
    },
}

ROLE_ALIASES = {
    "human": "user",
    "gpt": "assistant",
    "bot": "assistant",
    "model": "assistant",
    "function": "tool",
    "observation": "tool",
}


# --------------------------------------------------------------------- config
def deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if (isinstance(value, dict)
                and isinstance(result.get(key), dict)):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | None) -> dict:
    config = copy.deepcopy(DEFAULTS)
    if path:
        override = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(override, dict):
            raise SystemExit("config must be a JSON object")
        config = deep_merge(config, override)
    return config


def normalize_source(source) -> dict:
    if isinstance(source, str):
        source = {"path": source}
    if not isinstance(source, dict) or not source.get("path"):
        raise SystemExit(f"invalid source: {source!r}")
    return {
        "path": str(source["path"]),
        "format": source.get("format", "auto"),
        "messages_field": source.get("messages_field", "messages"),
        "tools_field": source.get("tools_field", "tools"),
        "system_field": source.get("system_field"),
        "id_field": source.get("id_field"),
        "limit": max(0, int(source.get("limit", 0))),
    }


# ---------------------------------------------------------------------- input
def expand_paths(pattern: str) -> list[Path]:
    path = Path(pattern)
    if path.is_dir():
        files: list[Path] = []
        for suffix in ("*.jsonl", "*.jsonl.gz", "*.json", "*.json.gz", "*.parquet"):
            files.extend(sorted(path.rglob(suffix)))
        if not files:
            raise SystemExit(f"no .jsonl/.json/.parquet files under {path}")
        return files
    if any(char in pattern for char in "*?["):
        files = [Path(item) for item in sorted(glob.glob(pattern, recursive=True))]
        if not files:
            raise SystemExit(f"pattern matched no files: {pattern}")
        return files
    if not path.is_file():
        raise SystemExit(f"source does not exist: {path}")
    return [path]


def detect_format(path: Path, requested: str) -> str:
    if requested and requested != "auto":
        if requested not in ("jsonl", "json", "parquet"):
            raise SystemExit(f"unknown source format: {requested!r}")
        return requested
    name = path.name.lower()
    if name.endswith(".parquet"):
        return "parquet"
    if name.endswith((".jsonl", ".jsonl.gz")):
        return "jsonl"
    if name.endswith((".json", ".json.gz")):
        return "json"
    raise SystemExit(f"cannot detect format from suffix: {path}")


def iter_file(path: Path, fmt: str):
    if fmt == "parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
            yield from batch.to_pylist()
        return

    opener = gzip.open if str(path).endswith(".gz") else open
    if fmt == "jsonl":
        with opener(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
        return
    if fmt == "json":
        with opener(path, "rt", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            for key in ("data", "rows", "samples"):
                if key in data:
                    data = data[key]
                    break
        if not isinstance(data, list):
            raise SystemExit(f"JSON source must be a list or contain a data list: {path}")
        yield from data
        return
    raise SystemExit(f"unknown source format: {fmt}")


def iter_source(source: dict):
    for path in expand_paths(source["path"]):
        fmt = detect_format(path, source["format"])
        for index, row in enumerate(iter_file(path, fmt)):
            yield path, index, row


# ----------------------------------------------------------------- normalize
def content_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text") is not None:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(value)


def parse_json_field(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def fallback_messages(row: dict):
    prompt = row.get("prompt")
    response = row.get("response") or row.get("completion")
    if prompt is not None and response is not None:
        return [
            {"role": "user", "content": content_text(prompt)},
            {"role": "assistant", "content": content_text(response)},
        ]

    instruction = row.get("instruction", row.get("question"))
    output = row.get("output", row.get("answer"))
    if instruction is not None and output is not None:
        user = content_text(instruction)
        extra = row.get("input")
        if extra:
            user = f"{user}\n{content_text(extra)}"
        return [
            {"role": "user", "content": user},
            {"role": "assistant", "content": content_text(output)},
        ]
    return None


def normalize_row(row: dict, source: dict):
    raw = row.get(source["messages_field"])
    if raw is None:
        raw = fallback_messages(row)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, list):
        return None

    messages = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).lower()
        role = ROLE_ALIASES.get(role, role)
        if role not in ("system", "user", "assistant", "tool"):
            continue
        message = {
            "role": role,
            "content": content_text(item.get("content")),
        }
        if item.get("reasoning") is not None:
            message["reasoning"] = content_text(item["reasoning"])
        if item.get("tool_calls"):
            message["tool_calls"] = parse_json_field(item["tool_calls"])
        if item.get("name") is not None:
            message["name"] = item["name"]
        if item.get("tool_call_id") is not None:
            message["tool_call_id"] = item["tool_call_id"]
        messages.append(message)
    if not messages:
        return None

    tools = row.get(source["tools_field"]) if source["tools_field"] else None
    tools = parse_json_field(tools)
    if tools is not None and not isinstance(tools, list):
        tools = None

    system_field = source["system_field"]
    if system_field:
        system = row.get(system_field)
        if system and not any(m["role"] == "system" for m in messages):
            messages.insert(0, {
                "role": "system",
                "content": content_text(system),
            })
    return messages, tools


def filter_reason(messages, tools, filters: dict) -> str | None:
    if len(messages) < int(filters["min_messages"]):
        return "too_few_messages"
    length = sum(len(m["content"]) for m in messages)
    if tools:
        length += len(json.dumps(tools, ensure_ascii=False))
    if length < int(filters["min_chars"]):
        return "too_short"
    if filters["max_chars"] and length > int(filters["max_chars"]):
        return "too_long"
    if filters["drop_empty_assistant"]:
        useful = any(
            m["role"] == "assistant"
            and (m["content"].strip() or m.get("tool_calls"))
            for m in messages
        )
        if not useful:
            return "no_assistant"
    return None


def content_hash(messages, tools) -> str:
    payload = json.dumps(
        {"messages": messages, "tools": tools},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_of(key: str, seed: int, val_ratio: float, test_ratio: float) -> str:
    digest = hashlib.blake2b(
        f"{seed}:{key}".encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big") / float(1 << 64)
    if value < test_ratio:
        return "test"
    if value < test_ratio + val_ratio:
        return "val"
    return "train"


def resolve_style(tokenizer, requested: str | None) -> str | None:
    if requested and requested != "auto":
        return requested
    template = tokenizer.chat_template or ""
    if "rwkv_prompt_template" not in template:
        print("note: tokenizer template is not the native RWKV template; "
              "using --prompt-style chatml", file=sys.stderr)
        return "chatml"
    return None


# -------------------------------------------------------------------- encode
_WORKER = {}


def _init_worker(model: str, style: str | None, think_mode: str) -> None:
    _WORKER["tok"] = AutoTokenizer.from_pretrained(
        model, trust_remote_code=True)
    _WORKER["style"] = style
    _WORKER["think"] = think_mode


def _encode_item(item):
    messages, tools = item
    style = choose_style(_WORKER["style"], messages, tools)
    try:
        return encode_example(
            _WORKER["tok"], messages, tools, style, _WORKER["think"])
    except (RuntimeError, ValueError, KeyError, TypeError):
        return None


def encode_examples(items, tokenizer, style, think_mode, workers, filters,
                    stats):
    min_assistant = int(filters["min_assistant_tokens"])

    def accept(result):
        if result is None:
            stats["encode_failed"] += 1
            return None
        ids, labels = result
        if not ids:
            stats["encode_failed"] += 1
            return None
        if sum(label != -100 for label in labels) < min_assistant:
            stats["assistant_filtered"] += 1
            return None
        return ids, labels

    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(tokenizer.name_or_path, style, think_mode),
        ) as pool:
            for result in pool.map(_encode_item, items, chunksize=64):
                accepted = accept(result)
                if accepted is not None:
                    yield accepted
    else:
        for messages, tools in items:
            current_style = choose_style(style, messages, tools)
            try:
                result = encode_example(
                    tokenizer, messages, tools, current_style, think_mode)
            except (RuntimeError, ValueError, KeyError, TypeError):
                result = None
            accepted = accept(result)
            if accepted is not None:
                yield accepted


# --------------------------------------------------------------------- write
def _parquet_schema():
    import pyarrow as pa

    return pa.schema([
        ("input_ids", pa.list_(pa.int32())),
        ("labels", pa.list_(pa.int32())),
        ("seq_lens", pa.list_(pa.int32())),
        ("pack_id", pa.int64()),
    ])


def write_split(rows, path: Path, output_format: str, stats: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    tokens = 0
    supervised = 0
    segments = 0

    if output_format == "jsonl":
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                row["pack_id"] = count
                handle.write(json.dumps(row) + "\n")
                tokens += len(row["input_ids"])
                supervised += sum(label != -100 for label in row["labels"])
                segments += len(row["seq_lens"])
                count += 1
    elif output_format == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        schema = _parquet_schema()
        writer = pq.ParquetWriter(path, schema, compression="zstd")
        batch = []
        try:
            for row in rows:
                row["pack_id"] = count
                tokens += len(row["input_ids"])
                supervised += sum(label != -100 for label in row["labels"])
                segments += len(row["seq_lens"])
                count += 1
                batch.append(row)
                if len(batch) >= 1024:
                    writer.write_table(
                        pa.Table.from_pylist(batch, schema=schema))
                    batch = []
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
        finally:
            writer.close()
    else:
        raise SystemExit(f"unknown output format: {output_format!r}")

    stats.update({
        "path": str(path),
        "packs": count,
        "tokens": tokens,
        "supervised_tokens": supervised,
        "segments": segments,
    })


# ----------------------------------------------------------------------- cli
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Raw conversations -> packed SFT data.")
    parser.add_argument("--config", default=None,
                        help="JSON config; CLI flags override it")
    parser.add_argument("--tokenizer", default=None,
                        help="converted RWKV-7 HF directory (tokenizer source)")
    parser.add_argument("--input", action="append", default=None,
                        help="source file/dir/glob; repeat for multiple sources")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--output-format", default=None,
                        choices=["jsonl", "parquet"])
    parser.add_argument("--pack-len", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--test-ratio", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--prompt-style", default=None,
                        choices=["auto", "bot", "function_calling", "chatml"])
    parser.add_argument("--think-mode", default=None,
                        choices=["none", "auto", "closed", "open"])
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--min-messages", type=int, default=None)
    parser.add_argument("--min-chars", type=int, default=None)
    parser.add_argument("--max-chars", type=int, default=None)
    parser.add_argument("--min-assistant-tokens", type=int, default=None)
    parser.add_argument("--dedup", action=argparse.BooleanOptionalAction,
                        default=None)
    return parser


def apply_cli(config: dict, args: argparse.Namespace) -> dict:
    if args.input:
        config["sources"] = [
            {"path": item, "format": "auto"} for item in args.input
        ]
    direct = {
        "tokenizer": args.tokenizer,
        "output_dir": args.output_dir,
        "output_format": args.output_format,
        "pack_len": args.pack_len,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "seed": args.seed,
        "prompt_style": args.prompt_style,
        "think_mode": args.think_mode,
        "workers": args.workers,
        "max_samples": args.max_samples,
    }
    for key, value in direct.items():
        if value is not None:
            config[key] = value
    filters = {
        "min_messages": args.min_messages,
        "min_chars": args.min_chars,
        "max_chars": args.max_chars,
        "min_assistant_tokens": args.min_assistant_tokens,
        "dedup": args.dedup,
    }
    for key, value in filters.items():
        if value is not None:
            config["filters"][key] = value
    return config


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    config = apply_cli(load_config(args.config), args)

    if not config.get("tokenizer"):
        parser.error("--tokenizer is required (or set `tokenizer` in --config)")
    if not config.get("sources"):
        parser.error("pass --input or set `sources` in --config")
    if int(config["pack_len"]) <= 0:
        parser.error("--pack-len must be positive")
    val_ratio = float(config["val_ratio"])
    test_ratio = float(config["test_ratio"])
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio > 1:
        parser.error("val_ratio/test_ratio must be non-negative and sum <= 1")
    if config["output_format"] not in ("jsonl", "parquet"):
        parser.error("output_format must be jsonl or parquet")

    started = time.time()
    sources = [normalize_source(item) for item in config["sources"]]
    tokenizer = AutoTokenizer.from_pretrained(
        config["tokenizer"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    style = resolve_style(tokenizer, config.get("prompt_style"))

    filters = config["filters"]
    splits: dict[str, list] = {"train": [], "val": [], "test": []}
    seen: set[str] = set()
    accepted_total = 0
    stats = {
        "read": 0,
        "normalized": 0,
        "deduplicated": 0,
        "filtered": {},
        "sources": [],
        "encode_failed": 0,
        "assistant_filtered": 0,
        "splits": {name: {"examples": 0} for name in splits},
        "elapsed_s": 0.0,
    }
    limit_hit = False

    for source in sources:
        source_stats = {"path": source["path"], "rows": 0, "accepted": 0}
        for _, _, row in iter_source(source):
            if source["limit"] and source_stats["rows"] >= source["limit"]:
                break
            stats["read"] += 1
            source_stats["rows"] += 1

            normalized = normalize_row(row, source)
            if normalized is None:
                stats["filtered"]["unparsable"] = (
                    stats["filtered"].get("unparsable", 0) + 1)
                continue
            messages, tools = normalized
            stats["normalized"] += 1

            reason = filter_reason(messages, tools, filters)
            if reason is not None:
                stats["filtered"][reason] = (
                    stats["filtered"].get(reason, 0) + 1)
                continue

            digest = content_hash(messages, tools)
            if filters["dedup"] and digest in seen:
                stats["deduplicated"] += 1
                continue
            seen.add(digest)
            split_key = digest
            if source["id_field"] and row.get(source["id_field"]) is not None:
                split_key = f"{row[source['id_field']]}:{digest}"
            split = split_of(split_key, int(config["seed"]),
                             val_ratio, test_ratio)
            splits[split].append((messages, tools))
            source_stats["accepted"] += 1
            accepted_total += 1

            if (config["max_samples"]
                    and accepted_total >= int(config["max_samples"])):
                limit_hit = True
                break
        stats["sources"].append(source_stats)
        if limit_hit:
            break

    # Hash splitting can leave val/test empty on tiny datasets.  Keep at
    # least one example in train and move a deterministic tail row when a
    # requested split is empty.
    for name, ratio in (("test", test_ratio), ("val", val_ratio)):
        if ratio > 0 and not splits[name] and len(splits["train"]) > 1:
            splits[name].append(splits["train"].pop())
    if val_ratio > 0 and not splits["val"]:
        print("warning: val_ratio > 0 but the validation split is empty",
              file=sys.stderr)
    if test_ratio > 0 and not splits["test"]:
        print("warning: test_ratio > 0 but the test split is empty",
              file=sys.stderr)

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output_format = config["output_format"]

    for name in ("train", "val", "test"):
        items = splits[name]
        split_stats = stats["splits"][name]
        split_stats["examples"] = len(items)
        if not items:
            continue
        rows = encode_examples(
            items, tokenizer, style, config["think_mode"],
            int(config["workers"]), filters, stats)
        write_split(
            iter_packs(rows, int(config["pack_len"]), pad_id=pad_id),
            output_dir / f"{name}.{output_format}", output_format,
            split_stats)

    stats["elapsed_s"] = round(time.time() - started, 1)
    manifest = {
        "config": config,
        "tokenizer": config["tokenizer"],
        "prompt_style_used": style or "auto",
        "splits": stats["splits"],
        "sources": stats["sources"],
    }
    (output_dir / "pipeline_config.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    (output_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"DATA_PIPELINE_OK {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
