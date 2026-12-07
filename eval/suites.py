"""Evaluation suites: gsm8k, math500, aime25, humaneval, agent, bfcl."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

from .common import (
    DEFAULT_SYSTEM,
    clean_completion,
    exec_python_test,
    extract_math_answer,
    format_tool_messages,
    generate_batch,
    generate_rollouts,
    normalise_math,
    parse_tool_calls,
)

BFCL_DEFAULT_CATS = (
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
)

ALL_SUITES = ("gsm8k", "math500", "aime25", "humaneval", "agent", "bfcl")
# Heavier / higher-variance suites first so long-tail batches start immediately
# while fast uniform suites (humaneval, bfcl, agent) fill idle workers at the tail.
SUITE_SCHEDULE_ORDER = ("aime25", "math500", "gsm8k", "humaneval", "bfcl", "agent")


def _shard_slice(items: list, shard_idx: int, num_shards: int, limit: int = 0) -> list:
    if limit and limit > 0:
        items = items[:limit]
    if num_shards > 1:
        return items[shard_idx::num_shards]
    return items


def merge_suite_results(suite: str, partials: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-batch or per-shard partial dicts into one exact suite summary."""
    if not partials:
        if suite in ("gsm8k", "math500"):
            return {"n": 0, "hits": 0, "acc": 0.0, "truncated": 0, "truncated_rate": 0.0, "gen_tokens": 0, "samples": []}
        if suite == "aime25":
            return {
                "n": 0, "rollouts": 8, "temperature": 0.7, "total": 0, "correct": 0,
                "maj_ok": 0, "pass_ok": 0, "avg@k": 0.0, "maj@k": 0.0, "pass@k": 0.0,
                "truncated": 0, "truncated_rate": 0.0, "gen_tokens": 0,
            }
        if suite == "humaneval":
            return {"n": 0, "hits": 0, "pass@1": 0.0, "truncated": 0, "truncated_rate": 0.0, "gen_tokens": 0, "samples": []}
        if suite == "agent":
            return {
                "n": 0, "call_n": 0, "no_call_n": 0, "ok_valid": 0, "ok_name": 0,
                "ok_args": 0, "ok_no_call": 0, "valid_json": 0.0, "correct_name": 0.0,
                "args_present": 0.0, "no_false_call": 0.0, "gen_tokens": 0,
            }
        if suite == "bfcl":
            return {"n": 0, "hits": 0, "acc": 0.0, "categories": {}, "errors": {}, "gen_tokens": 0}
        return {"n": 0}

    gen_tokens = sum(int(s.get("gen_tokens", 0)) for s in partials)

    if suite in ("gsm8k", "math500"):
        n = sum(int(s["n"]) for s in partials)
        hits = sum(int(s["hits"]) for s in partials)
        truncated = sum(int(s.get("truncated", 0)) for s in partials)
        samples = [item for s in partials for item in s.get("samples", [])][:10]
        return {
            "n": n,
            "hits": hits,
            "acc": hits / max(n, 1),
            "truncated": truncated,
            "truncated_rate": truncated / max(n, 1),
            "gen_tokens": gen_tokens,
            "samples": samples,
        }

    if suite == "aime25":
        n = sum(int(s["n"]) for s in partials)
        total = sum(int(s["total"]) for s in partials)
        correct = sum(int(s["correct"]) for s in partials)
        maj_ok = sum(int(s["maj_ok"]) for s in partials)
        pass_ok = sum(int(s["pass_ok"]) for s in partials)
        truncated = sum(int(s.get("truncated", 0)) for s in partials)
        return {
            "n": n,
            "rollouts": int(partials[0].get("rollouts", 1)),
            "temperature": float(partials[0].get("temperature", 0.7)),
            "total": total,
            "correct": correct,
            "maj_ok": maj_ok,
            "pass_ok": pass_ok,
            "avg@k": correct / max(total, 1),
            "maj@k": maj_ok / max(n, 1),
            "pass@k": pass_ok / max(n, 1),
            "truncated": truncated,
            "truncated_rate": truncated / max(total, 1),
            "gen_tokens": gen_tokens,
        }

    if suite == "humaneval":
        n = sum(int(s["n"]) for s in partials)
        hits = sum(int(s["hits"]) for s in partials)
        truncated = sum(int(s.get("truncated", 0)) for s in partials)
        samples = [item for s in partials for item in s.get("samples", [])][:10]
        return {
            "n": n,
            "hits": hits,
            "pass@1": hits / max(n, 1),
            "truncated": truncated,
            "truncated_rate": truncated / max(n, 1),
            "gen_tokens": gen_tokens,
            "samples": samples,
        }

    if suite == "agent":
        n = sum(int(s["n"]) for s in partials)
        call_n = sum(int(s["call_n"]) for s in partials)
        no_call_n = sum(int(s["no_call_n"]) for s in partials)
        ok_valid = sum(int(s["ok_valid"]) for s in partials)
        ok_name = sum(int(s["ok_name"]) for s in partials)
        ok_args = sum(int(s["ok_args"]) for s in partials)
        ok_no_call = sum(int(s["ok_no_call"]) for s in partials)
        return {
            "n": n,
            "call_n": call_n,
            "no_call_n": no_call_n,
            "ok_valid": ok_valid,
            "ok_name": ok_name,
            "ok_args": ok_args,
            "ok_no_call": ok_no_call,
            "valid_json": ok_valid / max(call_n, 1),
            "correct_name": ok_name / max(call_n, 1),
            "args_present": ok_args / max(call_n, 1),
            "no_false_call": ok_no_call / max(no_call_n, 1),
            "gen_tokens": gen_tokens,
        }

    if suite == "bfcl":
        categories: dict[str, dict[str, int]] = {}
        errors: dict[str, int] = {}
        for s in partials:
            for cat, stat in s.get("categories", {}).items():
                dst = categories.setdefault(cat, {"n": 0, "ok": 0, "empty": 0})
                dst["n"] += int(stat["n"])
                dst["ok"] += int(stat["ok"])
                dst["empty"] += int(stat["empty"])
            for err_k, count in s.get("errors", {}).items():
                errors[err_k] = errors.get(err_k, 0) + int(count)
        total_n = sum(v["n"] for v in categories.values())
        total_ok = sum(v["ok"] for v in categories.values())
        return {
            "n": total_n,
            "hits": total_ok,
            "acc": total_ok / max(total_n, 1),
            "categories": categories,
            "errors": errors,
            "gen_tokens": gen_tokens,
        }

    raise ValueError(f"unknown suite: {suite!r}")


# --------------------------------------------------------------- math suites
def load_math_items(suite: str) -> list[tuple[str, str]]:
    from datasets import load_dataset

    if suite == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        return [(r["question"], r["answer"].split("####")[-1].strip()) for r in ds]
    if suite == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        return [(r["problem"], r["answer"]) for r in ds]
    if suite == "aime25":
        ds = load_dataset("MathArena/aime_2025", split="train")
        return [(r["problem"], str(r["answer"])) for r in ds]
    raise ValueError(f"unknown math suite: {suite!r}")


def eval_math_batch(
    model,
    tokenizer,
    chunk: list[tuple[str, str]],
    *,
    device: str,
    prompt_style: str,
    think: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    n = len(chunk)
    if n == 0:
        return merge_suite_results("gsm8k", [])
    think_opened = think == "open"
    convs = [
        [
            {"role": "system", "content": DEFAULT_SYSTEM},
            {
                "role": "user",
                "content": q
                + "\nPlease reason step by step, and put your final answer within \\boxed{}.",
            },
        ]
        for q, _ in chunk
    ]
    outputs = generate_batch(
        model,
        tokenizer,
        convs,
        max_new_tokens=max_new_tokens,
        device=device,
        prompt_style=prompt_style,
        think=think,
    )
    hits = 0
    truncated = 0
    total_gen_tokens = 0
    samples: list[dict[str, Any]] = []
    for (question, gold), (text, gen_tokens) in zip(chunk, outputs, strict=True):
        pred = extract_math_answer(text, think_opened=think_opened)
        target = normalise_math(gold)
        ok = bool(target) and pred == target
        hits += int(ok)
        total_gen_tokens += gen_tokens
        if gen_tokens >= max_new_tokens - 1:
            truncated += 1
        if len(samples) < 2:
            samples.append({"q": question[:100], "pred": pred, "gold": target, "ok": ok})
    return {
        "n": n,
        "hits": hits,
        "acc": hits / max(n, 1),
        "truncated": truncated,
        "truncated_rate": truncated / max(n, 1),
        "gen_tokens": total_gen_tokens,
        "samples": samples,
    }


def eval_math_suite(
    model,
    tokenizer,
    suite: str,
    *,
    device: str,
    prompt_style: str,
    think: str,
    max_new_tokens: int,
    batch_size: int = 1,
    limit: int = 0,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> dict[str, Any]:
    items = _shard_slice(load_math_items(suite), shard_idx, num_shards, limit)
    step = max(1, batch_size)
    partials = [
        eval_math_batch(
            model,
            tokenizer,
            items[start : start + step],
            device=device,
            prompt_style=prompt_style,
            think=think,
            max_new_tokens=max_new_tokens,
        )
        for start in range(0, len(items), step)
    ]
    return merge_suite_results(suite, partials)


def eval_aime_batch(
    model,
    tokenizer,
    items: list[tuple[str, str]],
    *,
    device: str,
    prompt_style: str,
    think: str,
    max_new_tokens: int,
    rollouts: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> dict[str, Any]:
    n = len(items)
    think_opened = think == "open"
    budget = max(max_new_tokens, 8192)
    total = correct = maj_ok = pass_ok = truncated = total_gen_tokens = 0

    for question, gold in items:
        target = normalise_math(gold)
        convs = [
            {"role": "system", "content": DEFAULT_SYSTEM},
            {
                "role": "user",
                "content": question
                + "\nPlease reason step by step, and put your final answer within \\boxed{}.",
            },
        ]
        outs = generate_rollouts(
            model,
            tokenizer,
            convs,
            rollouts=rollouts,
            max_new_tokens=budget,
            device=device,
            prompt_style=prompt_style,
            think=think,
            temperature=temperature,
            top_p=top_p,
        )
        answers = []
        for text, gen_tokens in outs:
            total_gen_tokens += gen_tokens
            if gen_tokens >= budget - 1:
                truncated += 1
            answers.append(extract_math_answer(text, think_opened=think_opened))
        hit_flags = [bool(target) and a == target for a in answers]
        total += rollouts
        correct += sum(hit_flags)
        pass_ok += int(any(hit_flags))
        counts = Counter(a for a in answers if a)
        if counts and counts.most_common(1)[0][0] == target:
            maj_ok += 1

    return {
        "n": n,
        "rollouts": rollouts,
        "temperature": temperature,
        "total": total,
        "correct": correct,
        "maj_ok": maj_ok,
        "pass_ok": pass_ok,
        "avg@k": correct / max(total, 1),
        "maj@k": maj_ok / max(n, 1),
        "pass@k": pass_ok / max(n, 1),
        "truncated": truncated,
        "truncated_rate": truncated / max(total, 1),
        "gen_tokens": total_gen_tokens,
    }


def eval_aime_suite(
    model,
    tokenizer,
    *,
    device: str,
    prompt_style: str,
    think: str,
    max_new_tokens: int,
    rollouts: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.95,
    limit: int = 0,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> dict[str, Any]:
    items = _shard_slice(load_math_items("aime25"), shard_idx, num_shards, limit)
    return eval_aime_batch(
        model,
        tokenizer,
        items,
        device=device,
        prompt_style=prompt_style,
        think=think,
        max_new_tokens=max_new_tokens,
        rollouts=rollouts,
        temperature=temperature,
        top_p=top_p,
    )


# ----------------------------------------------------------- humaneval suite
def load_humaneval_items() -> list[dict[str, str]]:
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    return [
        {
            "task_id": r["task_id"],
            "prompt": r["prompt"],
            "test": r["test"],
            "entry_point": r["entry_point"],
        }
        for r in ds
    ]


def eval_humaneval_batch(
    model,
    tokenizer,
    chunk: list[dict[str, str]],
    *,
    device: str,
    prompt_style: str,
    think: str,
    max_new_tokens: int = 1024,
) -> dict[str, Any]:
    n = len(chunk)
    if n == 0:
        return merge_suite_results("humaneval", [])
    think_opened = think == "open"
    convs = [
        [
            {"role": "system", "content": "You are an expert Python programmer."},
            {"role": "user", "content": item["prompt"] + "\nComplete the function above."},
        ]
        for item in chunk
    ]
    outputs = generate_batch(
        model,
        tokenizer,
        convs,
        max_new_tokens=max_new_tokens,
        device=device,
        prompt_style=prompt_style,
        think=think,
    )
    hits = 0
    truncated = 0
    total_gen_tokens = 0
    samples: list[dict[str, Any]] = []
    for item, (raw, gen_tokens) in zip(chunk, outputs, strict=True):
        total_gen_tokens += gen_tokens
        if gen_tokens >= max_new_tokens - 1:
            truncated += 1
        comp = clean_completion(raw, think_opened=think_opened)
        program = (
            item["prompt"] + comp + "\n" + item["test"] + f"\ncheck({item['entry_point']})\n"
        )
        ok = bool(comp) and exec_python_test(program)
        hits += int(ok)
        if len(samples) < 2:
            samples.append({"task": item["task_id"], "passed": ok})

    return {
        "n": n,
        "hits": hits,
        "pass@1": hits / max(n, 1),
        "truncated": truncated,
        "truncated_rate": truncated / max(n, 1),
        "gen_tokens": total_gen_tokens,
        "samples": samples,
    }


def eval_humaneval_suite(
    model,
    tokenizer,
    *,
    device: str,
    prompt_style: str,
    think: str,
    max_new_tokens: int = 1024,
    batch_size: int = 1,
    limit: int = 0,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> dict[str, Any]:
    items = _shard_slice(load_humaneval_items(), shard_idx, num_shards, limit)
    step = max(1, batch_size)
    partials = [
        eval_humaneval_batch(
            model,
            tokenizer,
            items[start : start + step],
            device=device,
            prompt_style=prompt_style,
            think=think,
            max_new_tokens=max_new_tokens,
        )
        for start in range(0, len(items), step)
    ]
    return merge_suite_results("humaneval", partials)


# ----------------------------------------------------- built-in agent suite
AGENT_TOOLS: dict[str, dict[str, Any]] = {
    "get_weather": {"city": "Paris"},
    "send_email": {"to": "a@b.com", "subject": "Hi"},
    "search_flights": {"from": "PEK", "to": "SHA"},
    "create_calendar_event": {"title": "Standup", "time": "9am"},
    "translate_text": {"text": "hello", "target": "zh"},
    "get_stock_price": {"symbol": "AAPL"},
    "play_music": {"query": "jazz"},
    "set_timer": {"minutes": 10},
    "get_directions": {"origin": "A", "destination": "B"},
    "convert_currency": {"amount": 100, "from": "USD", "to": "CNY"},
    "search_web": {"query": "rwkv"},
    "get_exchange_rate": {"base": "USD", "quote": "EUR"},
    "create_reminder": {"text": "call mom", "time": "18:00"},
    "book_hotel": {"city": "Tokyo", "nights": 3},
    "get_news": {"topic": "technology"},
    "calculate_bmi": {"height_cm": 180, "weight_kg": 75},
    "send_sms": {"to": "+123", "message": "hi"},
    "get_forecast": {"city": "Berlin", "days": 3},
    "order_food": {"restaurant": "pizza place", "items": "margherita"},
    "lookup_definition": {"word": "serendipity"},
    "schedule_meeting": {"attendees": "team", "date": "Monday"},
    "get_recipe": {"dish": "pancakes"},
    "convert_units": {"value": 10, "from": "km", "to": "miles"},
    "find_restaurant": {"city": "Rome", "cuisine": "italian"},
    "check_balance": {"account": "savings"},
    "pay_bill": {"bill": "electricity", "amount": 80},
    "get_stock_history": {"symbol": "TSLA", "period": "1y"},
    "summarize_text": {"text": "long article"},
    "generate_image": {"prompt": "a cat"},
    "get_traffic": {"route": "A to B"},
}

AGENT_CASES: list[tuple[str, list[str], str, str | None]] = [
    ("call", ["get_weather"], "What is the weather in Paris right now?", "get_weather"),
    ("call", ["send_email"], "Send an email to a@b.com titled Hi.", "send_email"),
    ("call", ["search_flights"], "Find flights from Beijing to Shanghai.", "search_flights"),
    ("call", ["create_calendar_event"], "Put a standup at 9am on my calendar.", "create_calendar_event"),
    ("call", ["translate_text"], "Translate 'hello' into Chinese.", "translate_text"),
    ("call", ["get_stock_price"], "What is the price of AAPL?", "get_stock_price"),
    ("call", ["play_music"], "Play some jazz.", "play_music"),
    ("call", ["set_timer"], "Set a timer for 10 minutes.", "set_timer"),
    ("call", ["get_directions"], "Directions from A to B please.", "get_directions"),
    ("call", ["convert_currency"], "Convert 100 USD to CNY.", "convert_currency"),
    ("call", ["search_web"], "Search the web for RWKV.", "search_web"),
    ("call", ["create_reminder"], "Remind me to call mom at 18:00.", "create_reminder"),
    ("call", ["book_hotel"], "Book a hotel in Tokyo for 3 nights.", "book_hotel"),
    ("call", ["get_news"], "What is the latest technology news?", "get_news"),
    ("call", ["calculate_bmi"], "My height is 180 cm and weight 75 kg, what is my BMI?", "calculate_bmi"),
    ("call", ["send_sms"], "Text +123 saying hi.", "send_sms"),
    ("call", ["get_forecast"], "Give me the 3 day forecast for Berlin.", "get_forecast"),
    ("call", ["order_food"], "Order a margherita from the pizza place.", "order_food"),
    ("call", ["lookup_definition"], "What does serendipity mean?", "lookup_definition"),
    ("call", ["schedule_meeting"], "Schedule a meeting with the team on Monday.", "schedule_meeting"),
    ("call", ["get_recipe"], "How do I make pancakes?", "get_recipe"),
    ("call", ["convert_units"], "Convert 10 km to miles.", "convert_units"),
    ("call", ["find_restaurant"], "Find an italian restaurant in Rome.", "find_restaurant"),
    ("call", ["check_balance"], "What is my savings account balance?", "check_balance"),
    ("call", ["pay_bill"], "Pay the electricity bill, 80 dollars.", "pay_bill"),
    ("call", ["get_stock_history"], "Show me TSLA stock history for the last year.", "get_stock_history"),
    ("call", ["summarize_text"], "Summarize this long article for me.", "summarize_text"),
    ("call", ["generate_image"], "Draw a cat.", "generate_image"),
    ("call", ["get_traffic"], "How is the traffic on the route from A to B?", "get_traffic"),
    ("call", ["get_exchange_rate"], "What is the USD to EUR exchange rate?", "get_exchange_rate"),
    ("no_call", ["get_weather"], "What is the capital of France?", None),
    ("no_call", ["send_email"], "Explain what an email is in one sentence.", None),
    ("no_call", ["set_timer"], "What is 2 + 2?", None),
    ("no_call", ["play_music"], "Who wrote Hamlet?", None),
    ("no_call", ["get_stock_price"], "Define what a stock is.", None),
    ("no_call", ["translate_text"], "Is 'hello' a greeting?", None),
    ("no_call", ["search_web"], "Explain what a search engine does.", None),
    ("no_call", ["get_news"], "Is news plural or singular?", None),
    ("no_call", ["calculate_bmi"], "What does BMI stand for?", None),
    ("no_call", ["book_hotel"], "What is a hotel?", None),
    ("no_call", ["get_recipe"], "What is a recipe?", None),
    ("no_call", ["generate_image"], "What is a pixel?", None),
    ("no_call", ["send_sms"], "When was SMS invented?", None),
    ("no_call", ["check_balance"], "What does a bank do?", None),
    ("no_call", ["convert_units"], "Why do countries use different units?", None),
    ("choose", ["get_weather", "search_flights"], "Will it rain in Paris tomorrow?", "get_weather"),
    ("choose", ["get_stock_price", "convert_currency"], "How much is 50 EUR in USD?", "convert_currency"),
    ("choose", ["play_music", "set_timer"], "Start a 10 minute timer.", "set_timer"),
    ("choose", ["send_email", "translate_text"], "Translate 'good morning' to Japanese.", "translate_text"),
    ("choose", ["get_directions", "search_flights"], "How do I drive from A to B?", "get_directions"),
    ("choose", ["create_calendar_event", "set_timer"], "Book a meeting at 3pm.", "create_calendar_event"),
    ("choose", ["get_weather", "get_forecast"], "What is the weather like right now in Oslo?", "get_weather"),
    ("choose", ["get_forecast", "get_weather"], "What is the 5-day outlook for Oslo?", "get_forecast"),
    ("choose", ["search_web", "lookup_definition"], "What does the word 'ephemeral' mean?", "lookup_definition"),
    ("choose", ["lookup_definition", "search_web"], "Find the latest news about the new GPU.", "search_web"),
    ("choose", ["get_news", "search_web"], "Give me today's headlines about technology.", "get_news"),
    ("choose", ["send_sms", "send_email"], "Text +123 that I am running late.", "send_sms"),
    ("choose", ["send_email", "send_sms"], "Email the team that the meeting moved.", "send_email"),
    ("choose", ["book_hotel", "find_restaurant"], "Reserve a room in Tokyo for 3 nights.", "book_hotel"),
    ("choose", ["find_restaurant", "book_hotel"], "Where can I eat italian food in Rome?", "find_restaurant"),
    ("choose", ["check_balance", "pay_bill"], "How much money is in my savings account?", "check_balance"),
    ("choose", ["pay_bill", "check_balance"], "Pay my electricity bill of 80 dollars.", "pay_bill"),
    ("choose", ["generate_image", "search_web"], "Draw a picture of a cat.", "generate_image"),
    ("choose", ["search_web", "generate_image"], "Look up pictures of cats online.", "search_web"),
    ("choose", ["order_food", "get_recipe"], "Order a margherita pizza.", "order_food"),
    ("choose", ["get_recipe", "order_food"], "How do I cook pancakes at home?", "get_recipe"),
    ("choose", ["convert_units", "convert_currency"], "Convert 10 km into miles.", "convert_units"),
    ("choose", ["convert_currency", "convert_units"], "Convert 250 GBP into JPY.", "convert_currency"),
    ("choose", ["create_reminder", "set_timer"], "Remind me at 18:00 to call mom.", "create_reminder"),
    ("choose", ["set_timer", "create_reminder"], "Count down 25 minutes for me.", "set_timer"),
    ("choose", ["get_traffic", "get_directions"], "How congested is the road from A to B?", "get_traffic"),
    ("choose", ["get_directions", "get_traffic"], "Give me the driving route from A to B.", "get_directions"),
    ("choose", ["summarize_text", "translate_text"], "Condense this article into three sentences.", "summarize_text"),
    ("choose", ["translate_text", "summarize_text"], "Say 'good night' in German.", "translate_text"),
    ("choose", ["get_stock_price", "get_stock_history"], "What is AAPL trading at today?", "get_stock_price"),
    ("choose", ["get_stock_history", "get_stock_price"], "Show me TSLA over the past year.", "get_stock_history"),
    ("args", ["get_weather"], "Weather in Berlin?", "get_weather"),
    ("args", ["translate_text"], "Translate 'cat' to French.", "translate_text"),
    ("args", ["set_timer"], "Timer for 25 minutes.", "set_timer"),
    ("args", ["convert_currency"], "Convert 250 GBP to JPY.", "convert_currency"),
    ("args", ["send_email"], "Mail bob@x.com with subject Report.", "send_email"),
    ("args", ["search_flights"], "Flights from PEK to SHA please.", "search_flights"),
    ("args", ["create_calendar_event"], "Put a review at 4pm on my calendar.", "create_calendar_event"),
    ("args", ["get_stock_price"], "How much is MSFT right now?", "get_stock_price"),
    ("args", ["play_music"], "Put on some lofi beats.", "play_music"),
    ("args", ["get_directions"], "Route from the office to the airport.", "get_directions"),
    ("args", ["book_hotel"], "Book 2 nights in Osaka.", "book_hotel"),
    ("args", ["send_sms"], "Text +456 saying on my way.", "send_sms"),
    ("args", ["calculate_bmi"], "BMI for 165 cm and 60 kg.", "calculate_bmi"),
    ("args", ["get_forecast"], "Forecast for Rome for 5 days.", "get_forecast"),
    ("args", ["convert_units"], "Convert 3 miles to km.", "convert_units"),
    ("args", ["pay_bill"], "Pay the water bill, 45 dollars.", "pay_bill"),
    ("args", ["create_reminder"], "Remind me at 09:30 to stretch.", "create_reminder"),
    ("args", ["get_news"], "News about space exploration.", "get_news"),
    ("args", ["search_web"], "Search for transformers v5 release notes.", "search_web"),
    ("args", ["generate_image"], "Generate a picture of a sunset over the sea.", "generate_image"),
    ("call", ["get_weather"], "Do I need an umbrella in London today?", "get_weather"),
    ("call", ["send_email"], "Email alice@x.com about the budget.", "send_email"),
    ("call", ["search_flights"], "Any flights from Shanghai to Tokyo?", "search_flights"),
    ("call", ["create_calendar_event"], "Add a dentist appointment at 10am.", "create_calendar_event"),
    ("call", ["translate_text"], "How do you say 'thank you' in Spanish?", "translate_text"),
    ("call", ["get_stock_price"], "What's NVDA trading at?", "get_stock_price"),
    ("call", ["play_music"], "Put on some classical music.", "play_music"),
    ("call", ["set_timer"], "Start a 5 minute countdown.", "set_timer"),
    ("call", ["get_directions"], "Navigate from my hotel to the museum.", "get_directions"),
    ("call", ["convert_currency"], "How many JPY is 500 USD?", "convert_currency"),
    ("call", ["search_web"], "Look up the RWKV-7 paper.", "search_web"),
    ("call", ["create_reminder"], "Remind me to take medicine at 8pm.", "create_reminder"),
    ("call", ["book_hotel"], "I need a room in Paris for 2 nights.", "book_hotel"),
    ("call", ["get_news"], "Any headlines about AI today?", "get_news"),
    ("call", ["calculate_bmi"], "BMI for 170 cm and 68 kg?", "calculate_bmi"),
    ("call", ["send_sms"], "Message +987 that I'll be late.", "send_sms"),
    ("call", ["get_forecast"], "Will it be sunny in Madrid over the next 3 days?", "get_forecast"),
    ("call", ["order_food"], "Get me a pepperoni pizza delivered.", "order_food"),
    ("call", ["lookup_definition"], "Define 'obfuscate'.", "lookup_definition"),
    ("call", ["schedule_meeting"], "Set up a sync with design on Friday.", "schedule_meeting"),
    ("no_call", ["get_weather"], "How do weather forecasts work?", None),
    ("no_call", ["search_flights"], "What does a flight number mean?", None),
    ("no_call", ["create_calendar_event"], "Why do calendars have months?", None),
    ("no_call", ["get_directions"], "What is a compass?", None),
    ("no_call", ["convert_currency"], "What is a currency?", None),
    ("no_call", ["book_hotel"], "Who invented hotels?", None),
    ("no_call", ["get_forecast"], "Explain what a forecast is.", None),
    ("no_call", ["order_food"], "What is a pizza?", None),
    ("no_call", ["schedule_meeting"], "What makes a meeting productive?", None),
    ("no_call", ["lookup_definition"], "How do dictionaries work?", None),
    ("choose", ["get_weather", "get_news"], "Is it raining in Tokyo right now?", "get_weather"),
    ("choose", ["get_news", "get_weather"], "What happened in Tokyo today?", "get_news"),
    ("choose", ["send_sms", "send_email"], "Shoot a quick text to +123.", "send_sms"),
    ("choose", ["send_email", "send_sms"], "Send a formal message to hr@corp.com.", "send_email"),
    ("choose", ["set_timer", "create_reminder"], "Time 45 minutes for the pasta.", "set_timer"),
    ("choose", ["create_reminder", "set_timer"], "Remind me at 7am to jog.", "create_reminder"),
    ("choose", ["get_stock_price", "get_exchange_rate"], "How much is NVDA?", "get_stock_price"),
    ("choose", ["get_exchange_rate", "get_stock_price"], "What's the rate from USD to CHF?", "get_exchange_rate"),
    ("choose", ["convert_units", "convert_currency"], "Change 5 kg into pounds.", "convert_units"),
    ("choose", ["convert_currency", "convert_units"], "Change 300 USD into CAD.", "convert_currency"),
    ("choose", ["summarize_text", "translate_text"], "Give me a short version of this report.", "summarize_text"),
    ("choose", ["translate_text", "summarize_text"], "Put this paragraph into Russian.", "translate_text"),
    ("choose", ["find_restaurant", "order_food"], "Where should I eat in Lisbon?", "find_restaurant"),
    ("choose", ["order_food", "find_restaurant"], "Deliver sushi to my address.", "order_food"),
    ("choose", ["get_traffic", "get_directions"], "Is the highway jammed right now?", "get_traffic"),
    ("choose", ["get_directions", "get_traffic"], "How do I get to the station?", "get_directions"),
    ("choose", ["generate_image", "search_web"], "Create a logo for my coffee shop.", "generate_image"),
    ("choose", ["search_web", "generate_image"], "Google the best coffee shops.", "search_web"),
    ("choose", ["pay_bill", "check_balance"], "Settle my internet bill of 60.", "pay_bill"),
    ("choose", ["check_balance", "pay_bill"], "How much is left in my checking account?", "check_balance"),
    ("choose", ["get_recipe", "find_restaurant"], "How do I bake bread?", "get_recipe"),
    ("choose", ["find_restaurant", "get_recipe"], "Recommend a ramen place near me.", "find_restaurant"),
    ("args", ["get_weather"], "Is it warm in Cairo?", "get_weather"),
    ("args", ["translate_text"], "Say 'see you later' in Portuguese.", "translate_text"),
    ("args", ["convert_currency"], "Convert 88 AUD to INR.", "convert_currency"),
    ("args", ["set_timer"], "Timer 90 minutes.", "set_timer"),
    ("args", ["send_email"], "Email a@b.com with subject Invoice.", "send_email"),
    ("args", ["book_hotel"], "Book 4 nights in Berlin.", "book_hotel"),
    ("args", ["get_stock_price"], "Price of GOOG?", "get_stock_price"),
    ("args", ["calculate_bmi"], "BMI: 158 cm, 52 kg.", "calculate_bmi"),
    ("args", ["get_directions"], "From the gym to the library.", "get_directions"),
    ("args", ["play_music"], "Play some bebop.", "play_music"),
    ("args", ["get_forecast"], "3-day outlook for Lima.", "get_forecast"),
    ("args", ["convert_units"], "12 miles in km.", "convert_units"),
    ("args", ["create_reminder"], "Remind me at 21:15 to read.", "create_reminder"),
    ("args", ["get_news"], "News on quantum computing.", "get_news"),
    ("args", ["search_web"], "Look up SGLang docs.", "search_web"),
]


def _agent_tool_schema(name: str, props: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} helper",
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string"} for k in props},
            },
        },
    }


def eval_agent_batch(
    model,
    tokenizer,
    chunk: list[tuple[str, list[str], str, str | None]],
    *,
    device: str,
    prompt_style: str,
    think: str,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    n = len(chunk)
    if n == 0:
        return merge_suite_results("agent", [])
    think_opened = think == "open"
    convs = [
        format_tool_messages(
            [{"role": "user", "content": query}],
            [_agent_tool_schema(tool_name, AGENT_TOOLS[tool_name]) for tool_name in names],
        )
        for _, names, query, _ in chunk
    ]
    outputs = generate_batch(
        model,
        tokenizer,
        convs,
        max_new_tokens=max_new_tokens,
        device=device,
        prompt_style=prompt_style,
        think=think,
    )
    ok_valid = ok_name = ok_no_call = ok_args = 0
    no_call_n = args_n = total_gen_tokens = 0
    for (kind, _, _, expected), (text, gen_tokens) in zip(chunk, outputs, strict=True):
        total_gen_tokens += gen_tokens
        calls = parse_tool_calls(text, think_opened=think_opened)
        first = calls[0] if calls else None
        valid = bool(first and isinstance(first.get("arguments"), (dict, str)))
        name_ok = bool(first and first.get("name") == expected)
        if kind == "no_call":
            no_call_n += 1
            ok_no_call += int(len(calls) == 0)
        else:
            args_n += 1
            if first and isinstance(first.get("arguments"), dict):
                want = AGENT_TOOLS.get(expected or "", {})
                ok_args += int(all(k in first["arguments"] for k in want))
            ok_valid += int(valid)
            ok_name += int(name_ok)

    return {
        "n": n,
        "call_n": args_n,
        "no_call_n": no_call_n,
        "ok_valid": ok_valid,
        "ok_name": ok_name,
        "ok_args": ok_args,
        "ok_no_call": ok_no_call,
        "valid_json": ok_valid / max(args_n, 1),
        "correct_name": ok_name / max(args_n, 1),
        "args_present": ok_args / max(args_n, 1),
        "no_false_call": ok_no_call / max(no_call_n, 1),
        "gen_tokens": total_gen_tokens,
    }


def eval_agent_suite(
    model,
    tokenizer,
    *,
    device: str,
    prompt_style: str,
    think: str,
    max_new_tokens: int = 512,
    batch_size: int = 1,
    limit: int = 0,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> dict[str, Any]:
    cases = _shard_slice(AGENT_CASES, shard_idx, num_shards, limit)
    step = max(1, batch_size)
    partials = [
        eval_agent_batch(
            model,
            tokenizer,
            cases[start : start + step],
            device=device,
            prompt_style=prompt_style,
            think=think,
            max_new_tokens=max_new_tokens,
        )
        for start in range(0, len(cases), step)
    ]
    return merge_suite_results("agent", partials)


# ---------------------------------------------------------------- BFCL suite
def resolve_bfcl_data_dir(explicit: str | None = None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_dir():
            raise FileNotFoundError(f"BFCL data dir does not exist: {path}")
        return path
    try:
        import bfcl_eval
    except ImportError as exc:
        raise RuntimeError(
            "BFCL evaluation requires `bfcl_eval` (or pass --bfcl-data DIR)"
        ) from exc
    path = Path(bfcl_eval.__file__).resolve().parent / "data"
    if not path.is_dir():
        raise FileNotFoundError(f"BFCL data dir not found under {path}")
    return path


def bfcl_language_for_category(cat: str):
    from bfcl_eval.constants.enums import Language

    if "java" in cat and "javascript" not in cat:
        return Language.JAVA
    if "javascript" in cat:
        return Language.JAVASCRIPT
    return Language.PYTHON


def load_bfcl_items(
    data_dir: Path,
    cats: tuple[str, ...] = BFCL_DEFAULT_CATS,
    cases_per_cat: int = 0,
) -> list[tuple[str, dict[str, Any], Any]]:
    items: list[tuple[str, dict[str, Any], Any]] = []
    for cat in cats:
        src = data_dir / f"BFCL_v4_{cat}.json"
        if not src.exists():
            raise FileNotFoundError(f"BFCL category file missing: {src}")
        with src.open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        if cases_per_cat and cases_per_cat > 0:
            rows = rows[:cases_per_cat]
        gt: dict[str, Any] = {}
        gt_path = data_dir / "possible_answer" / f"BFCL_v4_{cat}.json"
        if gt_path.exists():
            with gt_path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        row = json.loads(line)
                        gt[row["id"]] = row["ground_truth"]
        for row in rows:
            items.append((cat, row, gt.get(row["id"])))
    return items


def eval_bfcl_batch(
    model,
    tokenizer,
    chunk: list[tuple[str, dict[str, Any], Any]],
    *,
    device: str,
    prompt_style: str,
    think: str,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    if not chunk:
        return merge_suite_results("bfcl", [])
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    think_opened = think == "open"
    convs = []
    for _, row, _ in chunk:
        base_msgs = row["question"][0] if row.get("question") else []
        tools = [
            {
                "type": "function",
                "function": {
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "parameters": fn.get(
                        "parameters", {"type": "object", "properties": {}}
                    ),
                },
            }
            for fn in row["function"]
        ]
        convs.append(format_tool_messages(base_msgs, tools))

    outputs = generate_batch(
        model,
        tokenizer,
        convs,
        max_new_tokens=max_new_tokens,
        device=device,
        prompt_style=prompt_style,
        think=think,
    )
    summary: dict[str, dict[str, int]] = {}
    errors: dict[str, int] = {}
    total_gen_tokens = 0
    for (cat, row, gt_row), (text, gen_tokens) in zip(chunk, outputs, strict=True):
        total_gen_tokens += gen_tokens
        stat = summary.setdefault(cat, {"n": 0, "ok": 0, "empty": 0})
        stat["n"] += 1
        calls = parse_tool_calls(text, think_opened=think_opened)
        parsed: list[dict[str, Any]] = []
        for call in calls:
            fn_args = call.get("arguments", {})
            if isinstance(fn_args, str):
                try:
                    fn_args = json.loads(fn_args)
                except json.JSONDecodeError:
                    fn_args = {}
            if not isinstance(fn_args, dict):
                fn_args = {}
            parsed.append({call["name"]: fn_args})

        if not parsed and not cat.startswith("irrelevance"):
            stat["empty"] += 1
        try:
            if cat.startswith("irrelevance"):
                ok = len(parsed) == 0
            else:
                lang = bfcl_language_for_category(cat)
                check = ast_checker(
                    row["function"],
                    parsed,
                    gt_row,
                    lang,
                    cat,
                    "gorilla-openfunctions-v2",
                )
                ok = bool(check["valid"])
        except Exception as exc:
            ok = False
            key = f"{cat}:{type(exc).__name__}"
            errors[key] = errors.get(key, 0) + 1
        stat["ok"] += int(ok)

    total_n = sum(v["n"] for v in summary.values())
    total_ok = sum(v["ok"] for v in summary.values())
    return {
        "n": total_n,
        "hits": total_ok,
        "acc": total_ok / max(total_n, 1),
        "categories": summary,
        "errors": errors,
        "gen_tokens": total_gen_tokens,
    }


def eval_bfcl_suite(
    model,
    tokenizer,
    *,
    device: str,
    prompt_style: str,
    think: str,
    max_new_tokens: int = 512,
    batch_size: int = 1,
    bfcl_data: str | None = None,
    bfcl_cats: tuple[str, ...] = BFCL_DEFAULT_CATS,
    cases_per_cat: int = 0,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> dict[str, Any]:
    data_dir = resolve_bfcl_data_dir(bfcl_data)
    all_items = load_bfcl_items(data_dir, cats=bfcl_cats, cases_per_cat=cases_per_cat)
    items = _shard_slice(all_items, shard_idx, num_shards, limit=0)
    step = max(1, batch_size)
    partials = [
        eval_bfcl_batch(
            model,
            tokenizer,
            items[start : start + step],
            device=device,
            prompt_style=prompt_style,
            think=think,
            max_new_tokens=max_new_tokens,
        )
        for start in range(0, len(items), step)
    ]
    return merge_suite_results("bfcl", partials)


# ------------------------------------------------ unified batch dispatchers
def load_suite_items(
    suite: str,
    *,
    limit: int = 0,
    bfcl_data: str | None = None,
    bfcl_cats: tuple[str, ...] = BFCL_DEFAULT_CATS,
) -> list[Any]:
    """Load all evaluation items for ``suite`` once (parent process)."""
    if suite in ("gsm8k", "math500", "aime25"):
        items: list[Any] = load_math_items(suite)
        return items[:limit] if (limit and limit > 0) else items
    if suite == "humaneval":
        items = load_humaneval_items()
        return items[:limit] if (limit and limit > 0) else items
    if suite == "agent":
        items = list(AGENT_CASES)
        return items[:limit] if (limit and limit > 0) else items
    if suite == "bfcl":
        data_dir = resolve_bfcl_data_dir(bfcl_data)
        return load_bfcl_items(data_dir, cats=bfcl_cats, cases_per_cat=limit)
    raise ValueError(f"unknown suite: {suite!r}")


def eval_suite_batch(
    suite: str,
    items: list[Any],
    model,
    tokenizer,
    *,
    device: str,
    prompt_style: str,
    think: str,
    max_new_tokens: int,
    code_max_new_tokens: int = 1024,
    tool_max_new_tokens: int = 512,
    aime_rollouts: int = 8,
    aime_temperature: float = 0.7,
    aime_top_p: float = 0.95,
) -> dict[str, Any]:
    """Evaluate a single batch of items for ``suite`` and return a mergeable partial dict."""
    if suite in ("gsm8k", "math500"):
        return eval_math_batch(
            model,
            tokenizer,
            items,
            device=device,
            prompt_style=prompt_style,
            think=think,
            max_new_tokens=max_new_tokens,
        )
    if suite == "aime25":
        return eval_aime_batch(
            model,
            tokenizer,
            items,
            device=device,
            prompt_style=prompt_style,
            think=think,
            max_new_tokens=max_new_tokens,
            rollouts=aime_rollouts,
            temperature=aime_temperature,
            top_p=aime_top_p,
        )
    if suite == "humaneval":
        return eval_humaneval_batch(
            model,
            tokenizer,
            items,
            device=device,
            prompt_style=prompt_style,
            think=think,
            max_new_tokens=code_max_new_tokens,
        )
    if suite == "agent":
        return eval_agent_batch(
            model,
            tokenizer,
            items,
            device=device,
            prompt_style=prompt_style,
            think=think,
            max_new_tokens=tool_max_new_tokens,
        )
    if suite == "bfcl":
        return eval_bfcl_batch(
            model,
            tokenizer,
            items,
            device=device,
            prompt_style=prompt_style,
            think=think,
            max_new_tokens=tool_max_new_tokens,
        )
    raise ValueError(f"unknown suite: {suite!r}")
