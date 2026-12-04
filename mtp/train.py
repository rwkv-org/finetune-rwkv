#!/usr/bin/env python
"""Train a frozen-base LightMTP draft head on a converted RWKV-7 HF model.

Supports single-process and Accelerate/DDP, packed JSONL, raw binidx windows,
and weighted binidx mixtures.  The base model is frozen; only the shared
LightMTP block is trained.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

os.environ.setdefault("RWKV7_KERNEL_BACKEND", "fla")

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "utils"))

from accelerate import Accelerator  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

from packing import (BinidxWindowDataset, MixtureBinidxDataset,  # noqa: E402
                     PackedDataset, build_targets, collate)
from .checkpoint import (load_mtp_state, save_mtp_safetensors,  # noqa: E402
                         state_dict_for_save)
from .head import MTPHead  # noqa: E402


def check_backend() -> None:
    backend = os.environ.get("RWKV7_KERNEL_BACKEND", "fla")
    if backend != "fla":
        return
    try:
        from fla.ops.rwkv7 import chunk_rwkv7
    except Exception as exc:
        raise RuntimeError(
            "RWKV7_KERNEL_BACKEND=fla requires flash-linear-attention; "
            "install flash-linear-attention==0.6.0 + fla-core==0.6.0, or set "
            "RWKV7_KERNEL_BACKEND=torch"
        ) from exc
    if "safe_gate" not in inspect.signature(chunk_rwkv7).parameters:
        raise RuntimeError(
            "installed FLA chunk_rwkv7 has no `safe_gate`; use "
            "flash-linear-attention==0.6.0 + fla-core==0.6.0, or the official "
            "main build with safe_gate, or set RWKV7_KERNEL_BACKEND=torch"
        )


def load_model(path: str, device: str):
    print(f"[mtp] loading base {path} on {device}", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        path,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    base.to(device)
    base.eval()
    base.requires_grad_(False)
    base.config.use_cache = False
    hidden = int(base.config.hidden_size)
    # LightMTP is defined with a 3.5x MLP, matching RWKV-PEFT's lightmlp
    # layout.  The base model's config.intermediate_size is 4x for some
    # checkpoints, so it is deliberately not used here.
    ffn = int(hidden * 3.5 // 32 * 32)
    print(f"[mtp] hidden={hidden} ffn={ffn}", flush=True)
    return base, hidden, ffn


def mtp_loss(base, head, batch, depth, criterion, step_weights,
             boundary_margin=None, compute_accept=False):
    device = next(head.parameters()).device
    seq_lens = batch["seq_lens"].to(device)
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    with torch.no_grad():
        if input_ids.size(0) > 1:
            bsz, seqlen = input_ids.shape
            lengths = seq_lens.reshape(bsz, -1)
            if lengths.size(1) != 1 or not bool((lengths == seqlen).all()):
                raise ValueError(
                    "micro-batch>1 currently requires one fixed-length "
                    "segment per row (binidx windows)")
            # One row with B isolated packed segments.  The model's
            # cu_seqlens path resets attention at each segment.
            flat_ids = input_ids.reshape(1, bsz * seqlen)
            flat_lens = torch.full((1, bsz), seqlen, dtype=torch.long,
                                   device=input_ids.device)
            out = base.model(input_ids=flat_ids, seq_lens=flat_lens,
                             use_cache=False)
            hidden = (out.last_hidden_state
                      if hasattr(out, "last_hidden_state") else out[0])
            hidden = hidden.reshape(bsz, seqlen, hidden.size(-1))
        else:
            out = base.model(input_ids=input_ids, seq_lens=seq_lens,
                             use_cache=False)
            hidden = (out.last_hidden_state
                      if hasattr(out, "last_hidden_state") else out[0])
        token_embeds = base.get_input_embeddings()(input_ids)
        base_logits = base.lm_head(hidden) if compute_accept else None
    targets = build_targets(input_ids, labels, seq_lens, depth,
                            boundary_margin=boundary_margin)
    return head.loss(hidden, token_embeds, targets, base.lm_head, criterion,
                     step_weights=step_weights, base_logits=base_logits)


class MTPTrainModule(nn.Module):
    """DDP-visible module: only the MTP head is registered; base stays frozen."""

    def __init__(self, base, head, depth, criterion, step_weights,
                 boundary_margin):
        super().__init__()
        self.head = head
        self._base = [base]
        self.depth = depth
        self.criterion = criterion
        self.step_weights = step_weights
        self.boundary_margin = boundary_margin

    def forward(self, batch, compute_accept: bool = False):
        return mtp_loss(self._base[0], self.head, batch, self.depth,
                        self.criterion, self.step_weights,
                        boundary_margin=self.boundary_margin,
                        compute_accept=compute_accept)


@torch.no_grad()
def evaluate(module, loader, accelerator=None):
    module.eval()
    total, count = 0.0, 0
    for batch in loader:
        try:
            loss = module(batch)
        except ValueError:
            continue
        total += float(loss.detach())
        count += 1
    module.train()
    if accelerator is not None:
        stats = torch.tensor([total, float(count)],
                             device=accelerator.device)
        stats = accelerator.reduce(stats, reduction="sum")
        total, count = float(stats[0]), int(stats[1])
    return total / count if count else float("nan")


def save_checkpoint(head, output_dir: Path, step: int, hidden: int, ffn: int,
                    depth: int, max_steps: int) -> None:
    state = state_dict_for_save(head)
    ckpt = output_dir / f"rwkv-0-step{step}-mtp.safetensors"
    meta = {"format": "pt", "step": str(step), "depth": str(depth)}
    save_mtp_safetensors(state, ckpt, metadata=meta)
    if step == max_steps:
        save_mtp_safetensors(state, output_dir / "rwkv-0-mtp.safetensors",
                             metadata=meta)
    cfg = {
        "mtp_type": "lightmlp",
        "mtp_depth": depth,
        "mtp_loop": True,
        "hidden_size": hidden,
        "intermediate_size": ffn,
        "norm_eps": 1e-5,
        "num_blocks": 1,
        "shared_lm_head": True,
        "num_parameters": sum(p.numel() for p in head.parameters()),
        "source_checkpoint": ckpt.name,
        "weight_file": "mtp.safetensors",
    }
    (output_dir / "mtp_config.json").write_text(
        json.dumps(cfg, indent=2) + "\n")
    print(f"[save] {ckpt}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="converted RWKV-7 HF directory")
    data = ap.add_mutually_exclusive_group(required=True)
    data.add_argument("--train-file", help="packed SFT JSONL")
    data.add_argument("--train-bin",
                      help="Megatron .bin/.idx prefix (e.g. data/binidx/train)")
    data.add_argument("--train-mix",
                      help="JSON with weighted binidx sources and total_docs")
    ap.add_argument("--val-file", default=None)
    ap.add_argument("--val-bin", default=None)
    ap.add_argument("--ctx-len", type=int, default=2048)
    ap.add_argument("--limit-docs", type=int, default=0,
                    help="use only the first N docs (binidx) or mixture "
                         "samples; 0 = all")
    ap.add_argument("--boundary-margin", type=int, default=-1,
                    help="-1: depth for JSONL, 0 for binidx")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--lr-final", type=float, default=-1.0,
                    help="-1 keeps --lr constant; set 0 for decay-to-zero")
    ap.add_argument("--lr-schedule", default="constant",
                    choices=["constant", "cos"])
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--micro-batch", type=int, default=1,
                    help="sequences per forward per rank")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--loss-gamma", type=float, default=4.0)
    ap.add_argument("--loss-chunk", type=int, default=2048)
    ap.add_argument("--init-mtp", default="")
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--accept-every", type=int, default=1,
                    help="compute acceptance metrics every N optimizer steps; "
                         "0 disables them and skips the base LM head")
    ap.add_argument("--num-workers", type=int, default=0,
                    help="DataLoader worker processes")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--swanlab", action="store_true",
                    help="log to SwanLab (main process)")
    ap.add_argument("--swanlab-project", default="rwkv7-mtp")
    ap.add_argument("--swanlab-run", default=None)
    ap.add_argument("--swanlab-mode", default="online",
                    choices=["online", "offline", "local", "disabled"])
    args = ap.parse_args()

    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum,
        mixed_precision="bf16",
    )
    torch.manual_seed(args.seed + accelerator.process_index)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    check_backend()
    base, hidden, ffn = load_model(args.model, str(accelerator.device))
    head = MTPHead(hidden, ffn, depth=args.depth, loop=True,
                   loss_chunk=args.loss_chunk).to(
                       accelerator.device, dtype=torch.bfloat16)
    if args.init_mtp:
        state = load_mtp_state(args.init_mtp)
        state = {k.removeprefix("mtp."): v for k, v in state.items()}
        missing, unexpected = head.load_state_dict(state, strict=False)
        if unexpected:
            raise SystemExit(f"unexpected MTP keys: {unexpected[:3]}")
        print(f"[mtp] init: missing={len(missing)} unexpected={len(unexpected)}")
    n = sum(p.numel() for p in head.parameters())
    if accelerator.is_main_process:
        print(f"[mtp] depth={args.depth} ffn={ffn} trainable={n/1e6:.1f}M",
              flush=True)

    if args.train_mix:
        mix = json.loads(Path(args.train_mix).read_text())
        total_docs = args.limit_docs or int(mix.get("total_docs", 0))
        if total_docs <= 0:
            raise SystemExit(
                "--train-mix requires a positive `total_docs` in the JSON "
                "file, or an explicit --limit-docs"
            )
        train_ds = MixtureBinidxDataset(
            mix["sources"], total_docs=total_docs,
            seed=int(mix.get("seed", 20261114)), ctx_len=args.ctx_len)
        if accelerator.is_main_process:
            print(f"[data] mixture sources={len(mix['sources'])} "
                  f"counts={train_ds.source_counts}", flush=True)
    elif args.train_bin:
        train_ds = BinidxWindowDataset(args.train_bin, args.ctx_len,
                                       args.limit_docs)
    else:
        train_ds = PackedDataset(args.train_file)

    val_ds = None
    if args.val_bin:
        val_ds = BinidxWindowDataset(args.val_bin, args.ctx_len,
                                     args.limit_docs)
    elif args.val_file:
        val_ds = PackedDataset(args.val_file)

    boundary_margin = args.boundary_margin
    if boundary_margin < 0:
        boundary_margin = 0 if (args.train_bin or args.train_mix) else args.depth
    if accelerator.is_main_process:
        kind = "mixture" if args.train_mix else (
            "binidx" if args.train_bin else "jsonl")
        print(f"[data] {kind} boundary_margin={boundary_margin}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.micro_batch,
                              shuffle=True, num_workers=args.num_workers,
                              collate_fn=collate)
    val_loader = (DataLoader(val_ds, batch_size=args.micro_batch,
                             shuffle=False, num_workers=args.num_workers,
                             collate_fn=collate)
                  if val_ds is not None else None)

    criterion = nn.CrossEntropyLoss()
    step_weights = (MTPHead.step_weights(args.loss_gamma, args.depth)
                    if args.loss_gamma > 0 else None)
    module = MTPTrainModule(base, head, args.depth, criterion, step_weights,
                            boundary_margin)
    optimizer = torch.optim.AdamW(module.head.parameters(), lr=args.lr,
                                  betas=(0.9, 0.95),
                                  weight_decay=args.weight_decay)
    warmup = max(0, args.warmup)
    lr_final = args.lr if args.lr_final < 0 else args.lr_final

    if args.lr_schedule == "cos":
        def lr_lambda(step):
            if args.max_steps <= 0 or step >= args.max_steps:
                base_lr = lr_final
            else:
                base_lr = lr_final + 0.5 * (args.lr - lr_final) * (
                    1.0 + math.cos(math.pi * step / args.max_steps))
            if warmup and step < warmup:
                base_lr *= 0.01 + 0.99 * step / warmup
            return base_lr / args.lr if args.lr else 0.0
    else:
        def lr_lambda(step):
            return min(1.0, (step + 1) / warmup) if warmup else 1.0

    module, optimizer, train_loader = accelerator.prepare(
        module, optimizer, train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    if val_loader is not None:
        val_loader = accelerator.prepare(val_loader)
    if accelerator.is_main_process:
        global_batch = (accelerator.num_processes * args.micro_batch
                        * args.grad_accum)
        print(f"[batch] micro={args.micro_batch} accum={args.grad_accum} "
              f"world={accelerator.num_processes} global={global_batch}",
              flush=True)

    head_ref = accelerator.unwrap_model(module).head
    d = args.depth
    num = torch.zeros(d, device=accelerator.device)
    den = torch.zeros(d, device=accelerator.device)
    correct = torch.zeros(d, device=accelerator.device)
    tau_num = torch.zeros((), device=accelerator.device)
    tau_den = torch.zeros((), device=accelerator.device)
    tau_greedy_num = torch.zeros((), device=accelerator.device)
    tau_greedy_den = torch.zeros((), device=accelerator.device)
    loss_num = torch.zeros((), device=accelerator.device)
    loss_den = torch.zeros((), device=accelerator.device)

    log_file = None
    if accelerator.is_main_process:
        log_file = (out / "train_log.jsonl").open("w", encoding="utf-8")

    swan_run = None
    if (args.swanlab and accelerator.is_main_process
            and args.swanlab_mode != "disabled"):
        import swanlab
        swan_run = swanlab.init(
            project=args.swanlab_project,
            name=args.swanlab_run,
            mode=args.swanlab_mode,
            config={
                "model": args.model,
                "depth": args.depth,
                "lr": args.lr,
                "lr_final": lr_final,
                "lr_schedule": args.lr_schedule,
                "warmup": args.warmup,
                "grad_accum": args.grad_accum,
                "micro_batch": args.micro_batch,
                "world_size": accelerator.num_processes,
                "max_steps": args.max_steps,
                "data": args.train_mix or args.train_bin or args.train_file,
            },
        )
        print(f"[swanlab] project={args.swanlab_project} "
              f"run={args.swanlab_run} mode={args.swanlab_mode}", flush=True)

    module.train()
    step = 0
    started = time.time()

    while step < args.max_steps:
        for batch in train_loader:
            # Acceptance metrics need the frozen base LM head: a
            # [tokens, vocab] matmul plus two full-vocab softmaxes.  That is
            # pure logging overhead, so it is sampled rather than paid on
            # every micro-batch.  The training loss is unaffected.
            do_accept = (args.accept_every > 0
                         and (step + 1) % args.accept_every == 0)
            with accelerator.accumulate(module):
                try:
                    loss = module(batch, compute_accept=do_accept)
                except ValueError as exc:
                    if accelerator.is_main_process:
                        print(f"[skip] {exc}", flush=True)
                    continue
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(module.parameters(),
                                                args.max_grad_norm)
                optimizer.step()
                if accelerator.sync_gradients:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                if do_accept:
                    sums = head_ref.last_step_accept_sums
                    counts = head_ref.last_step_accept_counts
                    correct_sums = head_ref.last_step_correct_sums
                    for i in range(min(len(sums), d)):
                        num[i] += sums[i]
                        den[i] += counts[i]
                        correct[i] += correct_sums[i]
                    tau_num += head_ref.last_tau_sum
                    tau_den += head_ref.last_tau_count
                    tau_greedy_num += head_ref.last_tau_greedy_sum
                    tau_greedy_den += head_ref.last_tau_greedy_count
                valid_tokens = int((batch["labels"] != -100).sum())
                if valid_tokens:
                    loss_num += float(loss.detach()) * valid_tokens
                    loss_den += valid_tokens

            if not accelerator.sync_gradients:
                continue
            step += 1
            unwrapped = accelerator.unwrap_model(module)
            if step % args.log_every == 0 or step == args.max_steps:
                stats = torch.cat([
                    num, den, correct,
                    tau_num.reshape(1), tau_den.reshape(1),
                    tau_greedy_num.reshape(1), tau_greedy_den.reshape(1),
                    loss_num.reshape(1), loss_den.reshape(1),
                ])
                stats = accelerator.reduce(stats, reduction="sum")
                sums = stats[:d]
                counts = stats[d:2 * d].clamp_min(1.0)
                correct_s = stats[2 * d:3 * d]
                if args.accept_every > 0 and float(stats[d:2 * d].sum()) > 0:
                    rate = (sums / counts).tolist()
                    accuracy = (correct_s / counts).tolist()
                    tau_prob = (
                        float(stats[3 * d] / stats[3 * d + 1])
                        if float(stats[3 * d + 1]) > 0 else None)
                    tau_greedy = (
                        float(stats[3 * d + 2] / stats[3 * d + 3])
                        if float(stats[3 * d + 3]) > 0 else None)
                else:
                    rate, accuracy = [], []
                    tau_prob = tau_greedy = None
                loss_base = 3 * d + 4
                step_loss = (
                    float(stats[loss_base] / stats[loss_base + 1])
                    if float(stats[loss_base + 1]) > 0 else 0.0)
                num.zero_(); den.zero_(); correct.zero_()
                tau_num.zero_(); tau_den.zero_()
                tau_greedy_num.zero_(); tau_greedy_den.zero_()
                loss_num.zero_(); loss_den.zero_()
                if accelerator.is_main_process:
                    row = {
                        "step": step,
                        "loss": step_loss,
                        "rate": rate,
                        "accuracy": accuracy,
                        "tau_probabilistic": tau_prob,
                        "tau_greedy": tau_greedy,
                        "lr": scheduler.get_last_lr()[0],
                        "elapsed_s": round(time.time() - started, 1),
                    }
                    log_file.write(json.dumps(row) + "\n")
                    log_file.flush()
                    if swan_run is not None:
                        metrics = {
                            "train/loss": row["loss"],
                            "train/lr": row["lr"],
                            "train/elapsed_s": row["elapsed_s"],
                        }
                        for i, value in enumerate(rate):
                            metrics[f"accept/rate@{i}"] = value
                        for i, value in enumerate(accuracy):
                            metrics[f"accept/accuracy@{i}"] = value
                        if tau_prob is not None:
                            metrics["accept/tau_probabilistic"] = tau_prob
                        if tau_greedy is not None:
                            metrics["accept/tau_greedy"] = tau_greedy
                        swan_run.log(metrics, step=step)
                    print(f"[step {step}] loss={row['loss']:.4f} "
                          f"rate={[round(x, 4) for x in rate]} "
                          f"acc={[round(x, 4) for x in accuracy]} "
                          f"tau_prob={tau_prob} tau_greedy={tau_greedy} "
                          f"lr={row['lr']:.2e} elapsed={row['elapsed_s']}s",
                          flush=True)

            if (args.eval_every and val_loader is not None
                    and step % args.eval_every == 0):
                val = evaluate(module, val_loader, accelerator)
                if accelerator.is_main_process:
                    print(f"[eval] step={step} val_loss={val:.4f}", flush=True)
            if (args.save_every and step % args.save_every == 0
                    and step < args.max_steps):
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    save_checkpoint(unwrapped.head, out, step, hidden, ffn,
                                    args.depth, args.max_steps)
                accelerator.wait_for_everyone()
            if step >= args.max_steps:
                break

    if log_file is not None:
        log_file.close()
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(module)
        save_checkpoint(unwrapped.head, out, step, hidden, ffn, args.depth,
                        args.max_steps)
    accelerator.wait_for_everyone()
    if swan_run is not None:
        swan_run.finish()
    if accelerator.is_main_process:
        print(f"MTP_TRAIN_OK {step} {out.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
