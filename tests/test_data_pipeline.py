"""CPU-only tests for the data pipeline normalization/filter/split helpers."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "utils"))

from data_pipeline import (content_hash, filter_reason,  # noqa: E402
                           normalize_row, split_of)

SOURCE = {
    "messages_field": "messages",
    "tools_field": "tools",
    "system_field": None,
}

FILTERS = {
    "min_messages": 2,
    "min_chars": 1,
    "max_chars": 1000,
    "min_assistant_tokens": 1,
    "dedup": True,
    "drop_empty_assistant": True,
}


def test_normalize_messages_and_role_aliases():
    row = {"messages": [
        {"role": "human", "content": "hi"},
        {"role": "gpt", "content": "hello"},
    ]}
    messages, tools = normalize_row(row, SOURCE)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"] == "hello"
    assert tools is None


def test_normalize_keeps_tool_calls():
    row = {"messages": [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {
                "name": "get_weather",
                "arguments": "{\"city\": \"Paris\"}",
            }},
        ]},
    ]}
    messages, _ = normalize_row(row, SOURCE)
    assert messages[1]["tool_calls"][0]["function"]["name"] == "get_weather"


def test_normalize_prompt_response_fallback():
    messages, _ = normalize_row(
        {"prompt": "2+2?", "response": "4"}, SOURCE)
    assert messages == [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4"},
    ]


def test_normalize_instruction_output_fallback():
    messages, _ = normalize_row(
        {"instruction": "Add", "input": "1 2", "output": "3"}, SOURCE)
    assert messages[0]["content"] == "Add\n1 2"
    assert messages[1]["content"] == "3"


def test_filter_rejects_empty_assistant_and_short_rows():
    assert filter_reason(
        [{"role": "user", "content": "hi"},
         {"role": "assistant", "content": " "}], None, FILTERS
    ) == "no_assistant"
    assert filter_reason(
        [{"role": "assistant", "content": "ok"}], None, FILTERS
    ) == "too_few_messages"
    assert filter_reason(
        [{"role": "user", "content": "hi"},
         {"role": "assistant", "content": "x" * 2000}], None, FILTERS
    ) == "too_long"
    assert filter_reason(
        [{"role": "user", "content": "hi"},
         {"role": "assistant", "content": "ok"}], None, FILTERS
    ) is None


def test_content_hash_is_stable_and_content_sensitive():
    messages = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"}]
    assert content_hash(messages, None) == content_hash(messages, None)
    changed = [{"role": "user", "content": "hi"},
               {"role": "assistant", "content": "no"}]
    assert content_hash(messages, None) != content_hash(changed, None)


def test_split_is_deterministic_and_bounded():
    names = {split_of(f"row-{i}", seed=0, val_ratio=0.2,
                      test_ratio=0.1) for i in range(200)}
    assert names <= {"train", "val", "test"}
    assert "train" in names
    assert split_of("same", seed=0, val_ratio=0.2, test_ratio=0.1) == \
        split_of("same", seed=0, val_ratio=0.2, test_ratio=0.1)
