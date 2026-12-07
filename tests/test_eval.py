"""CPU-only tests for the unified evaluation toolkit."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.common import (  # noqa: E402
    _decode_with_rwkv7_cache,
    _stack_rwkv7_caches,
    clean_completion,
    extract_math_answer,
    format_tool_messages,
    normalise_math,
    parse_tool_calls,
    resolve_eos_pad,
    strip_thinking,
)
from eval.run_eval import (  # noqa: E402
    build_work_tasks,
    format_markdown_summary,
    merge_suite_shards,
    run_dynamic_eval,
)
from eval.suites import (  # noqa: E402
    bfcl_language_for_category,
    load_suite_items,
    merge_suite_results,
)


def test_strip_thinking_auto_and_open_modes():
    assert strip_thinking("<think>1+1=2</think>\n\\boxed{2}") == "\n\\boxed{2}"
    assert strip_thinking("<think>cut off mid thought") == ""
    # With think="open", prompt already opened <think>\n so generated text only has </think>
    assert strip_thinking("step 1\n</think>\n42", think_opened=True) == "\n42"
    assert strip_thinking("still thinking 42", think_opened=True) == ""
    assert strip_thinking("plain answer 42", think_opened=False) == "plain answer 42"


def test_extract_math_answer_precedence_and_normalization():
    assert normalise_math(" $1,234.00$ ") == "1234"
    assert normalise_math("\\dfrac{1}{2}") == "\\frac{1}{2}"
    assert extract_math_answer("Steps... \\boxed{42} and extra 99") == "42"
    assert extract_math_answer("Steps... #### 17") == "17"
    assert extract_math_answer("thinking 99\n</think>\nFinal: \\boxed{7}", think_opened=True) == "7"
    assert extract_math_answer("thinking 99 without closing tag", think_opened=True) == ""


def test_clean_completion_handles_fences_and_thinking():
    fenced = "reasoning...\n</think>\n```python\n    return x + 1\n```"
    assert clean_completion(fenced, think_opened=True) == "    return x + 1"

    raw_def = "Sure!\ndef foo(x):\n    return x * 2\n"
    assert clean_completion(raw_def) == "def foo(x):\n    return x * 2"


def test_parse_tool_calls_ignores_calls_inside_thinking_and_handles_parallel():
    reply = (
        "Maybe call <tool_call>{\"name\": \"fake\", \"arguments\": {}}</tool_call>\n"
        "</think>\n"
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\n"
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n</tool_call>"
    )
    calls = parse_tool_calls(reply, think_opened=True)
    assert len(calls) == 2
    assert [c["arguments"]["city"] for c in calls] == ["Paris", "Tokyo"]


def test_format_tool_messages_merges_system_prompt():
    tools = [{"type": "function", "function": {"name": "foo", "description": "d", "parameters": {}}}]
    msgs = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
    ]
    out = format_tool_messages(msgs, tools)
    assert out[0]["role"] == "system"
    assert "<tools>" in out[0]["content"]
    assert "Be brief." in out[0]["content"]
    assert out[1] == {"role": "user", "content": "hi"}


def test_resolve_eos_pad_dynamic():
    tok = SimpleNamespace(
        pad_token_id=0,
        eos_token_id=65531,
        get_vocab=lambda: {"<|endoftext|>": 0, "<|im_end|>": 65531},
    )
    eos, pad = resolve_eos_pad(tok)
    assert eos == [65531, 0]
    assert pad == 0

    qwen_tok = SimpleNamespace(
        pad_token_id=151643,
        eos_token_id=151645,
        get_vocab=lambda: {"<|im_end|>": 151645},
    )
    eos2, pad2 = resolve_eos_pad(qwen_tok)
    assert eos2 == [151645, 151643]
    assert pad2 == 151643


def test_bfcl_language_mapping():
    bfcl_eval = pytest.importorskip("bfcl_eval")
    _ = bfcl_eval
    from bfcl_eval.constants.enums import Language

    assert bfcl_language_for_category("simple_python") == Language.PYTHON
    assert bfcl_language_for_category("simple_java") == Language.JAVA
    assert bfcl_language_for_category("simple_javascript") == Language.JAVASCRIPT
    assert bfcl_language_for_category("parallel_multiple") == Language.PYTHON


def test_merge_suite_shards_and_markdown_table():
    gsm = merge_suite_shards("gsm8k", [
        {"n": 10, "hits": 8, "truncated": 1, "gen_tokens": 500, "samples": []},
        {"n": 10, "hits": 7, "truncated": 0, "gen_tokens": 400, "samples": []},
    ])
    assert gsm["n"] == 20 and gsm["hits"] == 15 and gsm["acc"] == pytest.approx(0.75)
    assert gsm["gen_tokens"] == 900

    bfcl = merge_suite_shards("bfcl", [
        {"n": 4, "hits": 3, "gen_tokens": 100, "categories": {"simple_python": {"n": 4, "ok": 3, "empty": 0}}, "errors": {}},
        {"n": 4, "hits": 4, "gen_tokens": 120, "categories": {"simple_python": {"n": 2, "ok": 2, "empty": 0}, "irrelevance": {"n": 2, "ok": 2, "empty": 0}}, "errors": {}},
    ])
    assert bfcl["n"] == 8 and bfcl["hits"] == 7
    assert bfcl["categories"]["simple_python"] == {"n": 6, "ok": 5, "empty": 0}
    assert bfcl["categories"]["irrelevance"] == {"n": 2, "ok": 2, "empty": 0}

    table = format_markdown_summary({"gsm8k": gsm, "bfcl": bfcl})
    assert "| gsm8k | 75.0% | 15/20 |" in table
    assert "| bfcl | 87.5% | 7/8 |" in table
    assert "bfcl/simple_python" in table


def _dummy_steal_worker(worker_id, gpu_id, log_path_str, cfg, task_q, result_q):
    import time

    Path(log_path_str).write_text(f"worker {worker_id} started\n", encoding="utf-8")
    result_q.put(("ready", worker_id, gpu_id, 0.01))
    done = 0
    while True:
        task = task_q.get()
        if task is None:
            break
        suite, chunk = task
        t0 = time.monotonic()
        # Simulate one slow straggler batch on worker 0 while worker 1 steals remaining tasks.
        if worker_id == 0 and done == 0 and cfg.get("slow_first"):
            time.sleep(0.25)
        else:
            time.sleep(0.01)
        hits = sum(1 for _, gold in chunk if gold == "ok")
        partial = {
            "n": len(chunk),
            "hits": hits,
            "acc": hits / max(len(chunk), 1),
            "truncated": 0,
            "truncated_rate": 0.0,
            "gen_tokens": 10 * len(chunk),
            "samples": [],
        }
        dt = time.monotonic() - t0
        done += 1
        result_q.put(("batch", worker_id, suite, len(chunk), dt, partial))
    result_q.put(("done", worker_id, done, done))


def _dummy_error_worker(worker_id, gpu_id, log_path_str, cfg, task_q, result_q):
    import os
    import time

    Path(log_path_str).write_text(f"worker {worker_id} failing\n", encoding="utf-8")
    result_q.put(("ready", worker_id, gpu_id, 0.01))
    if worker_id == 0:
        if cfg.get("hard_exit"):
            os._exit(2)
        result_q.put(("error", worker_id, "ValueError: simulated boom"))
        raise SystemExit(1)
    # Sibling worker blocks until terminated by coordinator.
    time.sleep(10.0)


def test_build_work_tasks_priority_and_chunking():
    suite_items = {
        "bfcl": list(range(5)),
        "gsm8k": list(range(6)),
        "aime25": list(range(3)),
        "math500": list(range(4)),
    }
    tasks = build_work_tasks(suite_items, batch_size=2)
    suite_order = [suite for suite, _ in tasks]
    # aime25 (chunk 1 x 3) -> math500 (chunk 2 x 2) -> gsm8k (chunk 2 x 3) -> bfcl (chunk 2,2,1)
    assert suite_order == [
        "aime25", "aime25", "aime25",
        "math500", "math500",
        "gsm8k", "gsm8k", "gsm8k",
        "bfcl", "bfcl", "bfcl",
    ]
    assert [len(chunk) for _, chunk in tasks] == [1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1]


def test_load_agent_items_and_empty_merge():
    items = load_suite_items("agent", limit=5)
    assert len(items) == 5
    for suite in ("gsm8k", "math500", "aime25", "humaneval", "agent", "bfcl"):
        empty = merge_suite_results(suite, [])
        assert empty["n"] == 0


def test_run_dynamic_eval_work_stealing_and_merge(tmp_path):
    suite_items = {
        "gsm8k": [(f"q{i}", "ok" if i % 2 == 0 else "no") for i in range(10)],
        "math500": [(f"m{i}", "ok") for i in range(6)],
    }
    results = run_dynamic_eval(
        ["gsm8k", "math500"],
        suite_items,
        worker_gpus=["0", "1"],
        worker_cfg={"slow_first": True},
        batch_size=2,
        log_dir=tmp_path / "logs",
        tag="steal",
        worker_target=_dummy_steal_worker,
        progress_interval_s=0.0,
    )
    assert list(results.keys()) == ["gsm8k", "math500"]
    assert results["gsm8k"]["n"] == 10
    assert results["gsm8k"]["hits"] == 5
    assert results["gsm8k"]["gen_tokens"] == 100
    assert results["math500"]["n"] == 6
    assert results["math500"]["hits"] == 6
    assert results["math500"]["gen_tokens"] == 60


def test_run_dynamic_eval_propagates_worker_error_and_hard_exit(tmp_path):
    suite_items = {"gsm8k": [(f"q{i}", "ok") for i in range(4)]}
    with pytest.raises(RuntimeError, match="simulated boom"):
        run_dynamic_eval(
            ["gsm8k"],
            suite_items,
            worker_gpus=["0", "1"],
            worker_cfg={"hard_exit": False},
            batch_size=1,
            log_dir=tmp_path / "logs_err",
            tag="err",
            worker_target=_dummy_error_worker,
        )

    with pytest.raises(RuntimeError, match="exited unexpectedly"):
        run_dynamic_eval(
            ["gsm8k"],
            suite_items,
            worker_gpus=["0", "1"],
            worker_cfg={"hard_exit": True},
            batch_size=1,
            log_dir=tmp_path / "logs_crash",
            tag="crash",
            worker_target=_dummy_error_worker,
        )


def test_rwkv7_cache_stack_and_compacted_decode():
    import torch

    class _FakeLayer:
        def __init__(self, state_id: float):
            self.conv_state = torch.tensor([[state_id]])
            self.recurrent_state = torch.tensor([[state_id]])
            self.ffn_state = torch.tensor([[state_id]])
            self._seen_tokens = 1

        def batch_select_indices(self, idx):
            self.conv_state = self.conv_state.index_select(0, idx)
            self.recurrent_state = self.recurrent_state.index_select(0, idx)
            self.ffn_state = self.ffn_state.index_select(0, idx)

    class _FakeCache:
        def __init__(self, state_id: float):
            self.layers = [_FakeLayer(state_id)]

        def batch_select_indices(self, idx):
            for layer in self.layers:
                layer.batch_select_indices(idx)

    # Sequence 0 emits [10, 0(eos)]; sequence 1 emits [20, 21, 22, 0(eos)]; sequence 2 emits [0(eos)] immediately.
    scripts = {0: [10, 0], 1: [20, 21, 22, 0], 2: [0]}
    seen_batch_sizes: list[int] = []

    class _FakeModel:
        def __call__(self, cur, past_key_values, use_cache=True):
            bsz = cur.shape[0]
            seen_batch_sizes.append(bsz)
            logits = torch.full((bsz, 1, 32), -10.0)
            for pos in range(bsz):
                seq_id = int(past_key_values.layers[0].recurrent_state[pos, 0].item())
                step_idx = int(past_key_values.layers[0].conv_state[pos, 0].item()) + 1
                past_key_values.layers[0].conv_state[pos, 0] = float(step_idx)
                tok = scripts[seq_id][step_idx]
                logits[pos, 0, tok] = 10.0
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    caches = [_FakeCache(0.0), _FakeCache(1.0), _FakeCache(2.0)]
    for c in caches:
        c.layers[0].conv_state.zero_()
    stacked = _stack_rwkv7_caches(caches)
    gens = _decode_with_rwkv7_cache(
        _FakeModel(),
        stacked,
        first_toks=[10, 20, 0],
        eos_set={0},
        max_new_tokens=10,
        device="cpu",
    )
    assert gens == [[10], [20, 21, 22], []]
    # Seq 2 dropped before first decode step (bs=2), then seq 0 dropped after step 1 (bs=1, 1).
    assert seen_batch_sizes == [2, 1, 1]
