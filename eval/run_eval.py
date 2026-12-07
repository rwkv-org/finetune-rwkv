#!/usr/bin/env python
"""Unified multi-GPU / multi-process evaluation runner for RWKV-7 checkpoints.

Replaces the fragmented per-suite scripts and HTTP server pools with one
persistent dynamic work-stealing worker pool supporting all 6 suites:

  gsm8k      1319 math word problems (exact match)
  math500     500 competition math problems (\\boxed{} exact match)
  aime25       30 AIME 2025 problems (sampled avg@k / maj@k / pass@k)
  humaneval   164 Python coding tasks (subprocess test sandbox, pass@1)
  agent       163 built-in tool-calling cases (call / no_call / choose / args)
  bfcl       1390 BFCL v4 function-calling AST checks (7 core categories)

Examples:
  # Full v5 evaluation on 8 GPUs (4 worker processes per GPU = 32 workers):
  python eval/run_eval.py \\
    --model /path/to/checkpoint \\
    --suites gsm8k,math500,humaneval,bfcl \\
    --gpus 8 --per-gpu 4 --batch-size 4 --think auto \\
    --out-dir outputs/eval --tag v5

  # Quick single-GPU smoke test (in-process, no subprocess overhead):
  python eval/run_eval.py \\
    --model /path/to/checkpoint \\
    --suites gsm8k,humaneval,agent \\
    --gpus 1 --per-gpu 1 --limit 10 --out-dir outputs/eval --tag smoke
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from eval.common import load_model_and_tokenizer, resolve_prompt_style  # noqa: E402
from eval.suites import (  # noqa: E402
    ALL_SUITES,
    BFCL_DEFAULT_CATS,
    SUITE_SCHEDULE_ORDER,
    eval_suite_batch,
    load_suite_items,
    merge_suite_results,
)

# Backwards-compatible alias kept for tests and external scripts.
merge_suite_shards = merge_suite_results


def _suite_think(suite: str, args: argparse.Namespace) -> str:
    raw = args.bfcl_think if (suite == "bfcl" and args.bfcl_think) else args.think
    return "open" if raw == "true" else raw


def build_work_tasks(
    suite_items: dict[str, list[Any]],
    *,
    batch_size: int = 1,
) -> list[tuple[str, list[Any]]]:
    """Chunk loaded suite items into dynamic queue work units, heaviest suites first."""
    step = max(1, batch_size)
    priority = {name: idx for idx, name in enumerate(SUITE_SCHEDULE_ORDER)}
    ordered_suites = sorted(suite_items.keys(), key=lambda s: priority.get(s, len(priority)))
    tasks: list[tuple[str, list[Any]]] = []
    for suite in ordered_suites:
        items = suite_items[suite]
        # aime25 already batches `rollouts` completions per single problem.
        chunk_size = 1 if suite == "aime25" else step
        for start in range(0, len(items), chunk_size):
            tasks.append((suite, items[start : start + chunk_size]))
    return tasks


def _queue_worker(
    worker_id: int,
    gpu_id: str | None,
    log_path_str: str,
    cfg: dict[str, Any],
    task_q: Any,
    result_q: Any,
) -> None:
    log_fh = Path(log_path_str).open("w", encoding="utf-8", buffering=1)
    try:
        os.dup2(log_fh.fileno(), 1)
        os.dup2(log_fh.fileno(), 2)
        sys.stdout = log_fh
        sys.stderr = log_fh

        if gpu_id is not None and str(cfg["device"]).startswith("cuda"):
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        os.environ.setdefault("RWKV7_KERNEL_BACKEND", cfg.get("kernel_backend", "fla"))
        if cfg.get("offline"):
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["HF_DATASETS_OFFLINE"] = "1"

        t_load = time.monotonic()
        model, tokenizer = load_model_and_tokenizer(
            cfg["model"], device=cfg["device"], adapter=cfg.get("adapter")
        )
        prompt_style = resolve_prompt_style(tokenizer, cfg["prompt_style"])
        load_s = time.monotonic() - t_load
        print(
            f"[w{worker_id} gpu={gpu_id}] model ready in {load_s:.1f}s "
            f"(style={prompt_style}, device={cfg['device']})",
            flush=True,
        )
        result_q.put(("ready", worker_id, gpu_id, round(load_s, 2)))

        batches_done = 0
        items_done = 0
        while True:
            task = task_q.get()
            if task is None:
                break
            suite, chunk = task
            t0 = time.monotonic()
            partial = eval_suite_batch(
                suite,
                chunk,
                model,
                tokenizer,
                device=cfg["device"],
                prompt_style=prompt_style,
                think=cfg["suite_think"][suite],
                max_new_tokens=cfg["max_new_tokens"],
                code_max_new_tokens=cfg["code_max_new_tokens"],
                tool_max_new_tokens=cfg["tool_max_new_tokens"],
                aime_rollouts=cfg["aime_rollouts"],
                aime_temperature=cfg["aime_temperature"],
            )
            dt = time.monotonic() - t0
            batches_done += 1
            items_done += len(chunk)
            print(
                f"[w{worker_id} gpu={gpu_id}] {suite} n={len(chunk)} "
                f"gen={partial.get('gen_tokens', 0)} tok in {dt:.1f}s",
                flush=True,
            )
            result_q.put(("batch", worker_id, suite, len(chunk), dt, partial))

        print(
            f"[w{worker_id} gpu={gpu_id}] done: {batches_done} batches / {items_done} items",
            flush=True,
        )
        result_q.put(("done", worker_id, batches_done, items_done))
    except BaseException:
        tb = traceback.format_exc()
        print(tb, flush=True)
        try:
            result_q.put(("error", worker_id, tb))
        except Exception:
            pass
        raise SystemExit(1)
    finally:
        try:
            log_fh.flush()
            log_fh.close()
        except Exception:
            pass


def run_dynamic_eval(
    suites: list[str],
    suite_items: dict[str, list[Any]],
    *,
    worker_gpus: list[str | None],
    worker_cfg: dict[str, Any],
    batch_size: int,
    log_dir: Path,
    tag: str,
    worker_target: Callable[..., None] = _queue_worker,
    progress_interval_s: float = 30.0,
) -> dict[str, dict[str, Any]]:
    """Run all suites using a dynamic work-stealing pool of spawned workers."""
    tasks = build_work_tasks(suite_items, batch_size=batch_size)
    if not tasks:
        return {
            s: {**merge_suite_results(s, []), "elapsed_s": 0.0, "tok_per_s": 0.0, "worker_s": 0.0}
            for s in suites
        }

    num_workers = min(len(worker_gpus), len(tasks))
    active_gpus = worker_gpus[:num_workers]
    log_dir.mkdir(parents=True, exist_ok=True)

    ctx = mp.get_context("spawn")
    task_q = ctx.Queue(maxsize=max(64, num_workers * 4))
    result_q = ctx.Queue()
    stop_event = threading.Event()

    def _feeder() -> None:
        items_to_push: list[Any] = list(tasks) + [None] * num_workers
        for item in items_to_push:
            while not stop_event.is_set():
                try:
                    task_q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    continue
            if stop_event.is_set():
                return

    procs: list[tuple[int, Any, Path]] = []
    for w_id, gpu_id in enumerate(active_gpus):
        log_path = log_dir / f"{tag}_w{w_id}.log"
        proc = ctx.Process(
            target=worker_target,
            args=(w_id, gpu_id, str(log_path), worker_cfg, task_q, result_q),
            name=f"eval-w{w_id}",
        )
        proc.start()
        procs.append((w_id, proc, log_path))

    feeder_thread = threading.Thread(target=_feeder, daemon=True)
    feeder_thread.start()

    suite_totals = {s: len(suite_items[s]) for s in suites}
    suite_done = {s: 0 for s in suites}
    suite_partials: dict[str, list[dict[str, Any]]] = {s: [] for s in suites}
    suite_first_start: dict[str, float] = {}
    suite_last_end: dict[str, float] = {}
    suite_worker_s: dict[str, float] = {s: 0.0 for s in suites}

    t_pool = time.monotonic()
    last_progress_t = t_pool
    ready_count = 0
    done_ids: set[int] = set()
    aborted = False

    def _read_log_tail(path: Path, lines: int = 25) -> str:
        if not path.exists():
            return "(log file not created)"
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])

    try:
        while len(done_ids) < num_workers:
            try:
                msg = result_q.get(timeout=1.0)
            except queue.Empty:
                # Detect unexpected worker death (OOM / SIGKILL / segfault).
                for w_id, proc, log_path in procs:
                    if w_id not in done_ids and not proc.is_alive():
                        # Drain one last time in case an error message raced with exit.
                        try:
                            late = result_q.get_nowait()
                        except queue.Empty:
                            late = None
                        if late and late[0] == "error":
                            _, err_w, tb = late
                            raise RuntimeError(
                                f"[eval] worker {err_w} failed (log={procs[err_w][2]}):\n{tb}"
                            )
                        tail = _read_log_tail(log_path)
                        raise RuntimeError(
                            f"[eval] worker {w_id} exited unexpectedly (exitcode={proc.exitcode}, "
                            f"log={log_path}):\n{tail}"
                        )
                continue

            kind = msg[0]
            now = time.monotonic()

            if kind == "ready":
                ready_count += 1
                if ready_count == num_workers:
                    print(
                        f"[eval] {ready_count}/{num_workers} workers ready in {now - t_pool:.1f}s "
                        f"({len(tasks)} batches queued)",
                        flush=True,
                    )
            elif kind == "batch":
                _, _, suite, batch_n, dt, partial = msg
                suite_partials[suite].append(partial)
                suite_done[suite] += batch_n
                suite_worker_s[suite] += dt
                est_start = now - dt
                if suite not in suite_first_start or est_start < suite_first_start[suite]:
                    suite_first_start[suite] = est_start
                suite_last_end[suite] = now

                if suite_done[suite] >= suite_totals[suite]:
                    wall_s = max(suite_last_end[suite] - suite_first_start[suite], 1e-6)
                    print(
                        f"[eval] finished {suite} ({suite_done[suite]}/{suite_totals[suite]}) "
                        f"in {wall_s:.1f}s",
                        flush=True,
                    )
                elif progress_interval_s > 0 and (now - last_progress_t) >= progress_interval_s:
                    last_progress_t = now
                    status = " | ".join(
                        f"{s} {suite_done[s]}/{suite_totals[s]}" for s in suites
                    )
                    print(f"[eval] progress ({now - t_pool:.0f}s): {status}", flush=True)
            elif kind == "done":
                _, w_id, _, _ = msg
                done_ids.add(w_id)
            elif kind == "error":
                _, err_w, tb = msg
                raise RuntimeError(
                    f"[eval] worker {err_w} failed (log={procs[err_w][2]}):\n{tb}"
                )
    except BaseException:
        aborted = True
        stop_event.set()
        task_q.cancel_join_thread()
        result_q.cancel_join_thread()
        for _, proc, _ in procs:
            if proc.is_alive():
                proc.terminate()
        for _, proc, _ in procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2.0)
        raise
    finally:
        stop_event.set()
        feeder_thread.join(timeout=2.0)
        if not aborted:
            for _, proc, _ in procs:
                proc.join(timeout=10.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)
        task_q.close()
        result_q.close()

    results: dict[str, dict[str, Any]] = {}
    for suite in suites:
        merged = merge_suite_results(suite, suite_partials[suite])
        if suite in suite_first_start and suite in suite_last_end:
            wall_s = max(suite_last_end[suite] - suite_first_start[suite], 1e-6)
        else:
            wall_s = 0.0
        merged["elapsed_s"] = round(wall_s, 2)
        merged["worker_s"] = round(suite_worker_s[suite], 2)
        merged["tok_per_s"] = round(merged.get("gen_tokens", 0) / max(wall_s, 1e-6), 1)
        results[suite] = merged
    return results


def _run_suite_single_worker(
    suite: str,
    items: list[Any],
    model,
    tokenizer,
    prompt_style: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    think = _suite_think(suite, args)
    step = 1 if suite == "aime25" else max(1, args.batch_size)
    partials = [
        eval_suite_batch(
            suite,
            items[start : start + step],
            model,
            tokenizer,
            device=args.device,
            prompt_style=prompt_style,
            think=think,
            max_new_tokens=args.max_new_tokens,
            code_max_new_tokens=args.code_max_new_tokens,
            tool_max_new_tokens=args.tool_max_new_tokens,
            aime_rollouts=args.aime_rollouts,
            aime_temperature=args.aime_temperature,
        )
        for start in range(0, len(items), step)
    ]
    return merge_suite_results(suite, partials)


def format_markdown_summary(results: dict[str, dict[str, Any]]) -> str:
    lines = ["| suite | score | count | detail |", "|---|---:|---:|---|"]
    for suite, res in results.items():
        elapsed = res.get("elapsed_s", 0.0)
        tps = res.get("tok_per_s", 0.0)
        speed = f"{elapsed:.1f}s ({tps:.0f} tok/s)" if elapsed else ""
        if suite in ("gsm8k", "math500"):
            trunc = 100.0 * res.get("truncated_rate", 0.0)
            lines.append(
                f"| {suite} | {100*res['acc']:.1f}% | {res['hits']}/{res['n']} | "
                f"trunc={trunc:.1f}% {speed} |"
            )
        elif suite == "aime25":
            k = res.get("rollouts", 8)
            lines.append(
                f"| aime25 | avg@{k}={100*res['avg@k']:.1f}% | {res['correct']}/{res['total']} | "
                f"maj@{k}={100*res['maj@k']:.1f}% pass@{k}={100*res['pass@k']:.1f}% {speed} |"
            )
        elif suite == "humaneval":
            lines.append(
                f"| humaneval | {100*res['pass@1']:.1f}% | {res['hits']}/{res['n']} | {speed} |"
            )
        elif suite == "agent":
            lines.append(
                f"| agent | name={100*res['correct_name']:.1f}% | {res['ok_name']}/{res['call_n']} | "
                f"valid={100*res['valid_json']:.1f}% args={100*res['args_present']:.1f}% "
                f"no_call={100*res['no_false_call']:.1f}% ({res['ok_no_call']}/{res['no_call_n']}) {speed} |"
            )
        elif suite == "bfcl":
            lines.append(
                f"| bfcl | {100*res['acc']:.1f}% | {res['hits']}/{res['n']} | {speed} |"
            )
            for cat, stat in sorted(res.get("categories", {}).items()):
                n_c = stat["n"]
                ok_c = stat["ok"]
                lines.append(
                    f"|   bfcl/{cat} | {100*ok_c/max(n_c,1):.1f}% | {ok_c}/{n_c} | empty={stat['empty']} |"
                )
    return "\n".join(lines)


def _visible_gpus(requested_gpus: int) -> list[str]:
    env_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if env_vis:
        gpus = [g.strip() for g in env_vis.split(",") if g.strip()]
        return gpus[:requested_gpus]
    return [str(i) for i in range(requested_gpus)]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Unified RWKV-7 evaluation runner.")
    ap.add_argument("--model", required=True, help="converted HF model directory")
    ap.add_argument("--adapter", default=None, help="optional PEFT LoRA adapter dir")
    ap.add_argument(
        "--suites",
        default="gsm8k,math500,humaneval,bfcl",
        help=f"comma-separated suites from: {','.join(ALL_SUITES)}",
    )
    ap.add_argument(
        "--prompt-style",
        default="auto",
        choices=["auto", "chatml", "bot"],
    )
    ap.add_argument(
        "--think",
        default="auto",
        choices=["auto", "none", "true", "open", "closed"],
        help="default reasoning mode across suites ('true' is an alias for 'open')",
    )
    ap.add_argument(
        "--bfcl-think",
        default=None,
        choices=["auto", "none", "true", "open", "closed"],
        help="optional override for BFCL thinking mode (defaults to --think)",
    )
    ap.add_argument("--gpus", type=int, default=1, help="number of GPUs to use")
    ap.add_argument(
        "--per-gpu",
        type=int,
        default=1,
        help="concurrent worker processes per GPU (e.g. 4 on H100 saturates decode)",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="in-process left-padded greedy batch size per worker",
    )
    ap.add_argument("--max-new-tokens", type=int, default=8192, help="math token budget")
    ap.add_argument("--code-max-new-tokens", type=int, default=1024, help="HumanEval token budget")
    ap.add_argument("--tool-max-new-tokens", type=int, default=512, help="agent/BFCL token budget")
    ap.add_argument("--aime-rollouts", type=int, default=8)
    ap.add_argument("--aime-temperature", type=float, default=0.7)
    ap.add_argument("--bfcl-data", default=None, help="optional BFCL data directory override")
    ap.add_argument("--bfcl-cats", default=",".join(BFCL_DEFAULT_CATS))
    ap.add_argument("--limit", type=int, default=0, help="cap items per suite/category (0 = all)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="outputs/eval")
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--offline", action="store_true", help="set HF_HUB_OFFLINE=1 / HF_DATASETS_OFFLINE=1")
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    unknown = [s for s in suites if s not in ALL_SUITES]
    if unknown:
        ap.error(f"unknown suite(s): {unknown}; choose from {ALL_SUITES}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bfcl_cats = tuple(c.strip() for c in args.bfcl_cats.split(",") if c.strip())

    t_all = time.monotonic()
    suite_items: dict[str, list[Any]] = {}
    for suite in suites:
        suite_items[suite] = load_suite_items(
            suite,
            limit=args.limit,
            bfcl_data=args.bfcl_data,
            bfcl_cats=bfcl_cats,
        )

    total_workers = max(1, args.gpus * args.per_gpu)
    results: dict[str, dict[str, Any]] = {}

    if total_workers == 1:
        os.environ.setdefault("RWKV7_KERNEL_BACKEND", "fla")
        model, tokenizer = load_model_and_tokenizer(
            args.model, device=args.device, adapter=args.adapter
        )
        prompt_style = resolve_prompt_style(tokenizer, args.prompt_style)
        for suite in suites:
            print(
                f"[eval] running {suite} (in-process, n={len(suite_items[suite])}, "
                f"think={_suite_think(suite, args)})",
                flush=True,
            )
            t0 = time.monotonic()
            res = _run_suite_single_worker(
                suite, suite_items[suite], model, tokenizer, prompt_style, args
            )
            elapsed = max(time.monotonic() - t0, 1e-6)
            res["elapsed_s"] = round(elapsed, 2)
            res["tok_per_s"] = round(res.get("gen_tokens", 0) / elapsed, 1)
            results[suite] = res
    else:
        gpus = _visible_gpus(args.gpus)
        worker_gpus: list[str | None] = [
            gpus[i % len(gpus)] for i in range(len(gpus) * args.per_gpu)
        ]
        total_items = sum(len(v) for v in suite_items.values())
        print(
            f"[eval] dynamic queue pool: up to {len(worker_gpus)} workers across {len(gpus)} GPU(s) "
            f"({args.per_gpu}/gpu, bs={args.batch_size}) for suites={','.join(suites)} "
            f"({total_items} items)",
            flush=True,
        )
        worker_cfg: dict[str, Any] = {
            "model": args.model,
            "adapter": args.adapter,
            "device": "cuda:0" if str(args.device).startswith("cuda") else args.device,
            "prompt_style": args.prompt_style,
            "suite_think": {s: _suite_think(s, args) for s in suites},
            "max_new_tokens": args.max_new_tokens,
            "code_max_new_tokens": args.code_max_new_tokens,
            "tool_max_new_tokens": args.tool_max_new_tokens,
            "aime_rollouts": args.aime_rollouts,
            "aime_temperature": args.aime_temperature,
            "offline": bool(args.offline),
            "kernel_backend": os.environ.get("RWKV7_KERNEL_BACKEND", "fla"),
        }
        try:
            results = run_dynamic_eval(
                suites,
                suite_items,
                worker_gpus=worker_gpus,
                worker_cfg=worker_cfg,
                batch_size=args.batch_size,
                log_dir=out_dir / "logs",
                tag=args.tag,
            )
        except RuntimeError as exc:
            raise SystemExit(str(exc))

    total_elapsed = round(time.monotonic() - t_all, 2)
    payload = {
        "model": args.model,
        "adapter": args.adapter,
        "think": args.think,
        "bfcl_think": args.bfcl_think,
        "elapsed_s": total_elapsed,
        "suites": results,
    }
    out_file = out_dir / f"eval_{args.tag}.json"
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    table = format_markdown_summary(results)
    print("\n" + table + "\n")
    print(f"EVAL_OK {total_elapsed:.1f}s {out_file.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
