# finetune-rwkv

A minimal, runnable fine-tuning toolkit for **RWKV-7** models converted to
Hugging Face format:

- **Packed SFT** with TRL `SFTTrainer`, PEFT LoRA (or full fine-tuning) and
  Accelerate **FSDP2**;
- **frozen-base LightMTP** draft-head training for speculative decoding, on the
  packed SFT JSONL produced by the data pipeline;
- a configurable data pipeline, packing verification, adapter merging and
  deterministic shuffle helpers.

The repository deliberately does **not** contain datasets, checkpoints or
site-specific launch recipes. Paths and hyper-parameters are arguments.

## Layout

```text
train/train_packed.py       packed SFT trainer
train_mtp.py                CLI for the MTP trainer
eval/run_eval.py            unified multi-GPU evaluation runner (gsm8k/math500/aime25/humaneval/agent/bfcl)
eval/suites.py              suite loaders and graders
eval/common.py              shared generation, extraction and tool-call helpers
mtp/head.py                 LightMTP block / head and acceptance metrics
mtp/checkpoint.py           safetensors save/load helpers
mtp/train.py                frozen-base MTP training loop
utils/data_pipeline.py      configurable raw sources -> packed train/val/test
utils/prepare_data.py       single-source shortcut for the same encoders
utils/packing.py            packing, collate, MTP targets
utils/chat_format.py        native RWKV "bot" / ChatML formatter
utils/verify_packing.py     packed vs per-segment equivalence check
utils/shuffle_packs.py      bake a deterministic order into a parquet file
utils/merge_adapter.py      merge a LoRA adapter into a standalone model dir
run_fsdp2.sh                FSDP2 launcher for packed SFT
run_mtp.sh                  single-process MTP launcher
run_mtp_8gpu.sh             multi-GPU MTP launcher
configs/data_pipeline.example.json  example pipeline config
data/sample_messages.jsonl  tiny smoke dataset
tests/                      CPU-only tests
```

## Install

Python 3.10+ (tested with 3.12):

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

For the fast RWKV-7 kernels, install the pinned FLA pair from
`requirements.txt` (`flash-linear-attention==0.6.0` + `fla-core==0.6.0`) and
make sure `RWKV7_KERNEL_BACKEND=fla` (the launchers set this by default). The
training code also runs with the pure-PyTorch fallback:

```bash
RWKV7_KERNEL_BACKEND=torch ./run_mtp.sh ...
```

`run_fsdp2.sh` and the MTP launchers use `python3` by default. To use a
virtualenv, set `VENV=/path/to/.venv`.

## Data format

Each input row is a JSON object with a `messages` list:

```json
{"messages": [
  {"role": "system", "content": "You are a helpful assistant."},
  {"role": "user", "content": "What is 2 + 2?"},
  {"role": "assistant", "content": "4"}
]}
```

Tool-calling rows may also contain a top-level `tools` list and assistant
`tool_calls` / `tool` messages; see the native RWKV-7 chat template for the
exact rendering.

The pipeline and the single-source shortcut write one packed row per line:

```json
{
  "input_ids": [4096],
  "labels":    [4096],
  "seq_lens":  [2406, 1618, 72]
}
```

`labels` are **unshifted** assistant-only labels: the assistant token id at
supervised positions and `-100` for system/user/tool/padding tokens. Do not
pre-shift labels; the model performs the causal shift and uses `seq_lens` to
mask the last token of each segment.

## Data pipeline

`utils/data_pipeline.py` is the complete raw-to-training pipeline:

```text
JSONL / JSON / Parquet source(s)
        ↓  normalize to messages
        ↓  filter + de-duplicate
        ↓  deterministic train/val/test split
        ↓  chat format + assistant-only labels
        ↓  pack to pack_len with seq_lens
train.jsonl / val.jsonl / test.jsonl   (or .parquet)
        + stats.json + pipeline_config.json
```

It is source- and recipe-independent: paths, field names, ratios, filters,
format and packing are all configuration values.

### Quick start

```bash
python utils/data_pipeline.py \
  --tokenizer /path/to/converted-rwkv7-hf \
  --input data/sample_messages.jsonl \
  --output-dir data/packed_sample \
  --pack-len 512 \
  --val-ratio 0.25
```

The CLI accepts `--input` multiple times (files, directories or globs):

```bash
python utils/data_pipeline.py \
  --tokenizer /path/to/converted-rwkv7-hf \
  --input data/raw/a.jsonl \
  --input data/raw/b.parquet \
  --output-dir data/processed \
  --pack-len 4096 \
  --val-ratio 0.02 \
  --output-format parquet \
  --workers 8
```

### Config file

For a reproducible run, copy the example and edit it:

```bash
cp configs/data_pipeline.example.json my_pipeline.json
python utils/data_pipeline.py --config my_pipeline.json
```

The important fields:

| field | meaning |
|---|---|
| `tokenizer` | converted RWKV-7 HF directory used for encoding |
| `sources` | list of `{path, format, messages_field, tools_field, system_field, limit}` |
| `output_dir` | destination directory |
| `output_format` | `jsonl` or `parquet` |
| `pack_len` | tokens per packed row |
| `val_ratio`, `test_ratio` | deterministic content-hash split ratios |
| `seed` | split seed |
| `prompt_style` | `auto`, `bot`, `function_calling` or `chatml` |
| `think_mode` | `none`, `auto`, `closed` or `open` |
| `workers` | tokenizer worker processes |
| `max_samples` | global cap (`0` = no limit) |
| `filters` | `min_messages`, `min_chars`, `max_chars`, `min_assistant_tokens`, `dedup`, `drop_empty_assistant` |

A source can be a file, a directory (all `.jsonl`, `.json`, `.parquet` and
their `.gz` variants) or a glob. `format` defaults to `auto`.

### Accepted source schemas

The preferred schema is a `messages` list:

```json
{"messages": [
  {"role": "system", "content": "You are a helpful assistant."},
  {"role": "user", "content": "What is 2 + 2?"},
  {"role": "assistant", "content": "4"}
]}
```

The pipeline also accepts these fallback columns:

```json
{"prompt": "...", "response": "..."}
{"instruction": "...", "input": "...", "output": "..."}
```

Use `messages_field`, `tools_field`, `system_field` and `id_field` in a source
to adapt names. Rows with tools may carry a top-level `tools` list and
assistant `tool_calls`; `function_calling` is selected automatically for those
rows.

`assistant.tool_calls` are part of the supervised labels: the ChatML formatter
renders them as `<tool_call>{json}</tool_call>`, and the `function_calling`
template renders them in its native format. A top-level `tools` schema is only
rendered by `function_calling`; with ChatML, put the schema in the system
message (the ChatML formatter does not render a separate `tools` list).

### Outputs

Each split is written as `<split>.<format>` with `pack_id` included. A
`stats.json` records read/normalized/filtered/de-duplicated counts, per-split
examples, packs, tokens and supervised tokens; `pipeline_config.json` records
the resolved configuration and source list.

## Quick path: single-source packing

`utils/prepare_data.py` is a smaller convenience wrapper for one input file.
It shares the same formatter and packer as the pipeline, but it does not do
multi-source merging, filtering or Parquet output. Use the pipeline above when
you need those.

```bash
python utils/prepare_data.py \
  --model /path/to/converted-rwkv7-hf \
  --input data/sample_messages.jsonl \
  --output-dir data/packed_sample \
  --pack-len 512 \
  --val-samples 1
```

For the native RWKV-7 "bot" format (the `✿` format) and automatic
tool-format selection, omit `--prompt-style`:

- rows with tools or tool messages use `function_calling`;
- other rows use `bot`.

For a **ChatML** checkpoint, pass `--prompt-style chatml` (or omit it: the
script detects a non-native template and selects ChatML); its template does not
implement the RWKV-specific styles. The built-in formatter handles the Qwen
ChatML control tokens and assistant spans.

Useful flags:

| flag | meaning |
|---|---|
| `--pack-len` | tokens per packed row |
| `--val-samples` | examples held out for validation |
| `--max-samples` | cap source rows (`0` = all) |
| `--min-assistant-tokens` | drop rows with fewer supervised tokens |
| `--workers` | tokenizer worker processes |
| `--seed` | train/val shuffle seed |

ToolACE can be prepared directly:

```bash
python utils/prepare_data.py \
  --model /path/to/converted-rwkv7-hf \
  --toolace --max-samples 2000 \
  --pack-len 4096 --val-samples 100 \
  --output-dir data/packed_toolace
```

The sample dataset is intentionally tiny; use `--val-samples 1` with it.

## Packed SFT

```bash
MODEL=/path/to/converted-rwkv7-hf \
NUM_PROCESSES=8 \
./run_fsdp2.sh \
  --train-file data/packed_sample/train.jsonl \
  --val-file   data/packed_sample/val.jsonl \
  --output-dir outputs/sft_sample \
  --max-steps 20 \
  --pack-len 512 \
  --eval-steps 10 \
  --lora-r 8 \
  --lora-alpha 16
```

The script passes all arguments through to `train/train_packed.py` and wraps the
model's `RWKV7Block` for FSDP2. `NUM_PROCESSES` defaults to 1; set it to the
number of GPUs you want to use.

Common options:

| flag | meaning |
|---|---|
| `--full` | full fine-tuning instead of LoRA |
| `--train-emb-head` | also train the embedding matrix and LM head |
| `--emb-head-lr` | separate LR for emb/head (default: normal LR) |
| `--gradient-checkpointing` | recompute block activations (long contexts) |
| `--train-sampling-strategy sequential` | replay a file order baked by `shuffle_packs.py` |
| `--resume-from-checkpoint` | resume an interrupted run |
| `--swanlab --swanlab-project ...` | optional SwanLab logging |

The trainer uses `RWKV7ForCausalLM`'s own loss with `seq_lens`; TRL's
`SFTConfig(packing=True)` is not used because it assumes a standard
FlashAttention transformer and a fused LM head.

## MTP draft-head training

The base model is frozen; only the shared LightMTP block is trained. The head
reuses the base LM head for logits.

### Single process

```bash
MODEL=/path/to/converted-rwkv7-hf \
TRAIN=data/packed_sample/train.jsonl \
VAL=data/packed_sample/val.jsonl \
OUTPUT=outputs/mtp_sample \
./run_mtp.sh --max-steps 100 --depth 4 --lr 6e-4 --warmup 10
```

### Multi-GPU

`run_mtp_8gpu.sh` is a thin `accelerate launch` wrapper:

```bash
NUM_PROCESSES=8 ./run_mtp_8gpu.sh \
  --model /path/to/converted-rwkv7-hf \
  --train-file data/processed/train.jsonl \
  --val-file data/processed/val.jsonl \
  --output-dir outputs/mtp_8gpu \
  --depth 4 --lr 6e-4 --warmup 47 --loss-gamma 4.0 \
  --grad-accum 32 --max-steps 1000
```

The effective batch is `world_size * micro_batch * grad_accum`.

### Metrics and checkpoints

`--accept-every N` computes acceptance metrics every N optimizer steps. These
metrics need a full `[tokens, vocab]` base-LM-head forward plus two softmaxes,
so `--accept-every 0` disables them and makes training cheaper; the loss is
unaffected.

Checkpoints are written as:

```text
rwkv-0-step{N}-mtp.safetensors
rwkv-0-mtp.safetensors          # final
mtp_config.json
```

`--init-mtp` accepts both `.safetensors` and legacy `.pth` (same
hidden/ffn/depth). The LightMTP layout matches RWKV-PEFT's `lightmlp`
(3.5x MLP, one shared block), so the checkpoints can be converted with
RWKV-PEFT's `convert_lightmtp_sidecar.py`.

## Verify packing

`verify_packing.py` checks one packed row against independent per-segment
forwards:

```bash
python utils/verify_packing.py \
  --model /path/to/converted-rwkv7-hf \
  --data data/packed_sample/train.jsonl --row 0
```

A healthy row reports:

- `seq_lens` sum equals the packed token count;
- packed loss matches manual CE with boundary labels removed;
- packed loss matches the label-weighted per-segment loss;
- per-segment logit cosine is close to 1.0.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests are CPU-only and cover pipeline normalization/filter/split helpers,
packing, boundary masking, the lazy JSONL loader and collation.

## Deterministic data order

`utils/shuffle_packs.py` bakes a permutation into a parquet file and adds
`pack_id` / `src_row` columns. Use it with
`--train-sampling-strategy sequential` so a step can be replayed exactly:

```bash
python utils/shuffle_packs.py \
  --src data/packed/train.parquet \
  --dst data/packed/train_shuf.parquet --seed 0
```

## Evaluation

`eval/run_eval.py` runs `gsm8k`, `math500`, `aime25`, `humaneval`, `agent` (163
built-in tool-calling cases) and `bfcl` (BFCL v4 AST check) in-process across a
`--gpus × --per-gpu` dynamic work-stealing worker pool—no HTTP server pool
required:

```bash
python eval/run_eval.py \
  --model /path/to/converted-rwkv7-hf \
  --suites gsm8k,math500,humaneval,bfcl \
  --gpus 8 --per-gpu 4 --batch-size 4 \
  --think auto \
  --out-dir outputs/eval --tag run1
```

Single-GPU / LoRA adapter smoke check (in-process, no subprocess overhead):

```bash
python eval/run_eval.py \
  --model /path/to/converted-rwkv7-hf \
  --adapter outputs/sft_sample/checkpoint-20 \
  --suites gsm8k,humaneval,agent \
  --gpus 1 --per-gpu 1 --limit 10 \
  --out-dir outputs/eval --tag smoke
```

Outputs a merged `eval_<tag>.json` plus a Markdown summary table; per-worker logs
are kept under `<out-dir>/logs/`.

## Merge a LoRA adapter

```bash
python utils/merge_adapter.py \
  --base /path/to/converted-rwkv7-hf \
  --adapter outputs/sft_sample/checkpoint-20 \
  --out outputs/merged
```

The output is a normal converted RWKV-7 HF directory (config, safetensors,
custom model/tokenizer code and chat template).

## Troubleshooting

- **`chunk_rwkv7` has no `safe_gate`** — the installed FLA build is newer or
  older than the pinned pair. Install
  `flash-linear-attention==0.6.0` + `fla-core==0.6.0`, or set
  `RWKV7_KERNEL_BACKEND=torch`.
- **FSDP2 wrap error** — `run_fsdp2.sh` wraps `RWKV7Block`; keep the class name
  expected by your converted checkpoint or override `FSDP_WRAP_CLS`.
- **Out of memory on long packs** — enable `--gradient-checkpointing`, reduce
  `--pack-len`, or increase `--gradient-accumulation-steps`.
- **`seq_lens` mismatch** — repack the data; `sum(seq_lens)` must equal
  `len(input_ids)`.
- **ChatML data renders as the wrong format** — pass `--prompt-style chatml`.
  The native RWKV-7 template and a ChatML template are different formats.

## Environment

Tested with:

```text
Python 3.12
torch 2.13.0+cu130
transformers 5.21.0.dev0
trl 1.18.0
peft 0.21.2
accelerate 1.15.0
datasets 4.8.5
```

Minimums are in `requirements.txt`.

## License

Apache-2.0; see [LICENSE](LICENSE). The chat formatter in
`utils/chat_format.py` is adapted from the RWKV-7 HF conversion repository.
