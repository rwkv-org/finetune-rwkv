"""Shared inference, prompt rendering, answer extraction, and sandbox helpers."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT / "utils") not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT / "utils"))

from chat_format import IM_END, chat_prompt  # noqa: E402

DEFAULT_SYSTEM = "You are a helpful assistant."
TOOL_HEADER = (
    "You are a helpful assistant with access to the following functions:\n"
    "<tools>\n{tools}\n</tools>\n"
    'To call a function, reply with <tool_call>\n{{"name": "<name>", "arguments": <args>}}\n</tool_call>\n'
    "Tool results arrive inside <tool_response> blocks. If no function is needed, "
    "answer the user directly."
)

BOX_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
HASH_RE = re.compile(r"####\s*([^\n]+)")
CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


# ----------------------------------------------------------------- model / tok
def resolve_prompt_style(tokenizer, requested: str = "auto") -> str:
    if requested and requested != "auto":
        return requested
    template = getattr(tokenizer, "chat_template", None) or ""
    if "rwkv_prompt_template" not in template:
        return "chatml"
    return "bot"


def resolve_eos_pad(tokenizer) -> tuple[list[int], int]:
    """Derive stop token IDs and pad token ID dynamically from the tokenizer."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    eos_ids: list[int] = []

    raw_eos = tokenizer.eos_token_id
    if isinstance(raw_eos, int):
        eos_ids.append(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        eos_ids.extend(int(x) for x in raw_eos if x is not None)

    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    im_end_id = vocab.get(IM_END)
    if im_end_id is not None and int(im_end_id) not in eos_ids:
        eos_ids.insert(0, int(im_end_id))

    if pad_id not in eos_ids:
        eos_ids.append(int(pad_id))

    return eos_ids, int(pad_id)


def load_model_and_tokenizer(
    model_path: str,
    device: str = "cuda:0",
    adapter: str | None = None,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    model = model.to(device).eval()
    return model, tokenizer


# ------------------------------------------------------------------ generation
def _is_rwkv7_cache(cache: Any) -> bool:
    return (
        cache is not None
        and hasattr(cache, "layers")
        and len(cache.layers) > 0
        and hasattr(cache.layers[0], "recurrent_state")
        and hasattr(cache, "batch_select_indices")
    )


def _stack_rwkv7_caches(caches: list[Any]):
    import torch

    if len(caches) == 1:
        return caches[0]
    stacked = caches[0]
    for layer_idx, layer in enumerate(stacked.layers):
        for attr in ("conv_state", "recurrent_state", "ffn_state"):
            first = getattr(layer, attr, None)
            if first is not None:
                setattr(
                    layer,
                    attr,
                    torch.cat([getattr(c.layers[layer_idx], attr) for c in caches], dim=0),
                )
        layer._seen_tokens = max(c.layers[layer_idx]._seen_tokens for c in caches)
    return stacked


def _sample_next_tokens(logits, temperature: float | None, top_p: float):
    import torch

    if not temperature or temperature <= 0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / float(temperature)
    probs = torch.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_idx.gather(-1, sampled).squeeze(-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def _decode_with_rwkv7_cache(
    model,
    cache,
    first_toks: list[int],
    eos_set: set[int],
    max_new_tokens: int,
    device: str,
    *,
    temperature: float | None = None,
    top_p: float = 0.95,
) -> list[list[int]]:
    """Decode batched RWKV-7 sequences at seq_len=1 with active-slot EOS compaction."""
    import torch

    gens: list[list[int]] = [[] for _ in first_toks]
    active_orig: list[int] = []
    active_toks: list[int] = []
    for idx, tok_id in enumerate(first_toks):
        if tok_id not in eos_set:
            gens[idx].append(tok_id)
            active_orig.append(idx)
            active_toks.append(tok_id)

    if len(active_orig) < len(first_toks) and active_orig:
        cache.batch_select_indices(torch.tensor(active_orig, dtype=torch.long, device=device))

    step = 1
    while active_orig and step < max_new_tokens:
        cur = torch.tensor(active_toks, dtype=torch.long, device=device).unsqueeze(1)
        out = model(cur, past_key_values=cache, use_cache=True)
        nxts = _sample_next_tokens(out.logits[:, -1], temperature, top_p).tolist()
        keep_pos: list[int] = []
        new_orig: list[int] = []
        new_toks: list[int] = []
        for pos, (orig_i, tok_id) in enumerate(zip(active_orig, nxts, strict=True)):
            if tok_id not in eos_set:
                gens[orig_i].append(tok_id)
                keep_pos.append(pos)
                new_orig.append(orig_i)
                new_toks.append(tok_id)
        if len(keep_pos) < len(active_orig) and keep_pos:
            cache.batch_select_indices(torch.tensor(keep_pos, dtype=torch.long, device=device))
        active_orig = new_orig
        active_toks = new_toks
        step += 1

    return gens


def generate_batch(
    model,
    tokenizer,
    batch_messages: Sequence[Sequence[dict]],
    *,
    max_new_tokens: int,
    device: str,
    prompt_style: str = "chatml",
    think: str = "auto",
    temperature: float | None = None,
    top_p: float = 0.95,
) -> list[tuple[str, int]]:
    """Generate replies for one or more conversations; returns ``[(text, n_tokens)]``.

    For RWKV-7 checkpoints, prefills each prompt cleanly at batch size 1 (zero
    left-padding, avoiding chunk-boundary decay drift), stacks ``RWKV7Cache``,
    and runs compacted ``seq_len=1`` batched decode that drops finished items
    immediately on EOS. Falls back to ``model.generate`` for other models.
    """
    import torch

    if not batch_messages:
        return []
    if max_new_tokens <= 0:
        return [("", 0) for _ in batch_messages]

    eos_ids, pad_id = resolve_eos_pad(tokenizer)
    eos_set = set(eos_ids)
    prompts = [
        chat_prompt(tokenizer, msgs, style=prompt_style, think=think)
        for msgs in batch_messages
    ]

    with torch.no_grad():
        x0 = torch.tensor([prompts[0]], dtype=torch.long, device=device)
        out0 = model(x0, use_cache=True)
        if _is_rwkv7_cache(getattr(out0, "past_key_values", None)):
            caches = [out0.past_key_values]
            first_toks = [int(_sample_next_tokens(out0.logits[:, -1], temperature, top_p).item())]
            for ids in prompts[1:]:
                xi = torch.tensor([ids], dtype=torch.long, device=device)
                outi = model(xi, use_cache=True)
                caches.append(outi.past_key_values)
                first_toks.append(
                    int(_sample_next_tokens(outi.logits[:, -1], temperature, top_p).item())
                )
            cache = _stack_rwkv7_caches(caches)
            gens = _decode_with_rwkv7_cache(
                model,
                cache,
                first_toks,
                eos_set,
                max_new_tokens,
                device,
                temperature=temperature,
                top_p=top_p,
            )
            return [
                (tokenizer.decode(gen_ids, skip_special_tokens=True), len(gen_ids))
                for gen_ids in gens
            ]

    # Generic fallback for non-RWKV7 models.
    width = max(len(ids) for ids in prompts)
    input_ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(prompts), width), dtype=torch.long)
    for i, ids in enumerate(prompts):
        input_ids[i, width - len(ids) :] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, width - len(ids) :] = 1
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    gen_kwargs: dict[str, Any] = {
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "eos_token_id": eos_ids,
        "pad_token_id": pad_id,
        "tokenizer": tokenizer,
    }
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        gen_kwargs["do_sample"] = False

    with torch.no_grad():
        out = model.generate(input_ids, **gen_kwargs)
    results: list[tuple[str, int]] = []
    for row in out:
        gen_ids = row[width:].tolist()
        effective = 0
        for tok_id in gen_ids:
            if tok_id in eos_set:
                break
            effective += 1
        text = tokenizer.decode(gen_ids[:effective], skip_special_tokens=True)
        results.append((text, effective))
    return results


def generate_rollouts(
    model,
    tokenizer,
    messages: Sequence[dict],
    *,
    rollouts: int,
    max_new_tokens: int,
    device: str,
    prompt_style: str = "chatml",
    think: str = "auto",
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> list[tuple[str, int]]:
    """Sample ``rollouts`` independent continuations for one prompt in a single batch."""
    import torch

    if rollouts <= 0 or max_new_tokens <= 0:
        return [("", 0) for _ in range(max(rollouts, 0))]

    eos_ids, pad_id = resolve_eos_pad(tokenizer)
    eos_set = set(eos_ids)
    prompt = chat_prompt(tokenizer, messages, style=prompt_style, think=think)

    with torch.no_grad():
        x0 = torch.tensor([prompt], dtype=torch.long, device=device)
        out0 = model(x0, use_cache=True)
        cache0 = getattr(out0, "past_key_values", None)
        if _is_rwkv7_cache(cache0) and hasattr(cache0, "batch_repeat_interleave"):
            logits_rep = out0.logits[:, -1].expand(rollouts, -1)
            first_toks = _sample_next_tokens(logits_rep, temperature, top_p).tolist()
            if rollouts > 1:
                cache0.batch_repeat_interleave(rollouts)
            gens = _decode_with_rwkv7_cache(
                model,
                cache0,
                first_toks,
                eos_set,
                max_new_tokens,
                device,
                temperature=temperature,
                top_p=top_p,
            )
            return [
                (tokenizer.decode(gen_ids, skip_special_tokens=True), len(gen_ids))
                for gen_ids in gens
            ]

    x = torch.tensor([prompt], dtype=torch.long, device=device).repeat(rollouts, 1)
    with torch.no_grad():
        out = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=eos_ids,
            pad_token_id=pad_id,
            tokenizer=tokenizer,
        )
    width = x.shape[1]
    results: list[tuple[str, int]] = []
    for row in out:
        gen_ids = row[width:].tolist()
        effective = 0
        for tok_id in gen_ids:
            if tok_id in eos_set:
                break
            effective += 1
        text = tokenizer.decode(gen_ids[:effective], skip_special_tokens=True)
        results.append((text, effective))
    return results


# ----------------------------------------------------------- math extraction
def normalise_math(value: str) -> str:
    value = value.strip().strip("$").strip()
    value = value.replace("\\left", "").replace("\\right", "")
    value = value.replace("\\,", "").replace("\\!", "").replace(" ", "")
    value = value.replace("\\%", "").replace("%", "").replace(",", "")
    value = value.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    value = value.rstrip(".")
    if re.fullmatch(r"-?\d+\.0+", value):
        value = value.split(".")[0]
    return value


def strip_thinking(text: str, *, think_opened: bool = False) -> str:
    """Drop a reasoning block so downstream parsers only see the final answer.

    Handles both ``think="auto"`` (where the model emits ``<think>...</think>``)
    and ``think="open"`` (where the prompt already opened ``<think>\\n``, so the
    generated text only contains the closing ``</think>``).
    """
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1]
    if think_opened or "<think>" in text:
        # Generation hit the token budget inside the reasoning block: no answer.
        return ""
    return text


def extract_math_answer(response: str, *, think_opened: bool = False) -> str:
    text = strip_thinking(response, think_opened=think_opened)
    boxed = BOX_RE.findall(text)
    if boxed:
        return normalise_math(boxed[-1])
    hashed = HASH_RE.findall(text)
    if hashed:
        return normalise_math(hashed[-1])
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    return normalise_math(numbers[-1]) if numbers else ""


# ------------------------------------------------------------ code extraction
def clean_completion_legacy(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.split("\n```")[0]
    for marker in ("\nif __name__", "\n# Test", "\nprint(", "\n```"):
        text = text.split(marker)[0]
    return text


def clean_completion(text: str, *, think_opened: bool = False) -> str:
    """Extract a Python completion body cleanly from a ChatML/reasoning reply."""
    raw = strip_thinking(text, think_opened=think_opened).strip()
    if not raw:
        return ""
    if "```" in raw:
        parts = raw.split("```")
        for chunk in parts[1::2]:
            body = chunk.split("\n", 1)[1] if "\n" in chunk else chunk
            if body.strip():
                return body.rstrip()
    lines = raw.splitlines()
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("def ", "class ", "from ", "import ", "@")):
            return "\n".join(lines[i:]).rstrip()
    m = re.search(r"\b(?:def|class)\s+\w", raw)
    if m:
        start = raw.rfind("\n", 0, m.start()) + 1
        if start < m.start():
            start = m.start()
        return raw[start:].rstrip()
    return clean_completion_legacy(raw)


def exec_python_test(program: str, timeout: int = 10) -> bool:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
        fh.write(program)
        path = fh.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True,
            timeout=timeout,
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        Path(path).unlink(missing_ok=True)


# ------------------------------------------------------------ tool protocol
def format_tool_messages(
    messages: Sequence[dict],
    tools: Sequence[dict],
) -> list[dict]:
    """Inject Qwen/ChatML ``<tools>`` schema block into the system message."""
    normalized_tools = []
    for tool in tools:
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            normalized_tools.append({
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            })
        else:
            normalized_tools.append(tool)

    header = TOOL_HEADER.format(tools=json.dumps(normalized_tools, ensure_ascii=False))
    system_parts = [header]
    rest: list[dict] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(
                str(block.get("text", "")) for block in content if isinstance(block, dict)
            )
        content = content or ""
        if role == "system":
            if content.strip():
                system_parts.append(content)
        else:
            rest.append({"role": role, "content": content})
    return [{"role": "system", "content": "\n\n".join(system_parts)}] + rest


def parse_tool_calls(text: str, *, think_opened: bool = False) -> list[dict[str, Any]]:
    """Extract all valid ``<tool_call>{...}</tool_call>`` JSON objects outside thinking."""
    cleaned = strip_thinking(text, think_opened=think_opened)
    calls: list[dict[str, Any]] = []
    for match in CALL_RE.finditer(cleaned):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("name"):
            calls.append(payload)
    return calls
