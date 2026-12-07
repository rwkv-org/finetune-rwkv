"""CPU-only tests for the self-contained chat formatter."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "utils"))

from chat_format import build_pieces  # noqa: E402


def test_chatml_renders_structured_tool_calls():
    messages = [
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {
                "name": "get_weather",
                "arguments": {"city": "Paris"},
            }},
        ]},
    ]
    text, spans = build_pieces(messages, style="chatml", think="auto")
    assert "<tool_call>" in text
    assert "get_weather" in text
    assert "Paris" in text
    assert len(spans) == 1
    supervised = text[spans[0][0]:spans[0][1]]
    assert "<tool_call>" in supervised
    assert "get_weather" in supervised


def test_bot_rejects_tool_calls_instead_of_dropping_them():
    messages = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "get_weather"}},
        ]},
    ]
    with pytest.raises(ValueError, match="no tool-call rendering"):
        build_pieces(messages, style="bot", think="none")


def test_bot_render_keeps_answer():
    messages = [
        {"role": "user", "content": "1+1=?"},
        {"role": "assistant", "content": "2"},
    ]
    text, spans = build_pieces(messages, style="bot", think="none")
    assert text.endswith("2✿")
    assert text[spans[0][0]:spans[0][1]] == "2✿"


def test_bot_open_think_has_single_closing_bracket():
    messages = [
        {"role": "user", "content": "1+1=?"},
        {"role": "assistant", "reasoning": "add 1 and 1", "content": "2"},
    ]
    text, spans = build_pieces(messages, style="bot", think="open")
    assert "Bot✿<think>add 1 and 1</think>2✿" in text
    assert "<think>>" not in text
    assert text[spans[0][0]:spans[0][1]] == ">add 1 and 1</think>2✿"
