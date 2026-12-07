#!/usr/bin/env python
"""Packed SFT for RWKV-7 with TRL SFTTrainer + HF PEFT + FSDP2.

Why this is not just ``SFTConfig(packing=True)``:
  * TRL's built-in packing requires FlashAttention and assumes a standard
    transformer attention path.
  * RWKV-7 is a recurrent model.  Packing is expressed as ``seq_lens`` and is
    handled by ``RWKV7ForCausalLM`` + its FLA/torch kernels.
  * TRL's default SFT loss uses a fused LM-head path that is not aligned with
    the model's internal causal shift.  ``PackedSFTTrainer.compute_loss`` calls
    the model with ``labels`` and ``seq_lens`` and uses the model's own loss,
    which also masks segment boundaries.

Run under Accelerate/FSDP2:
    accelerate launch --use_fsdp --fsdp_version 2 ... train_packed.py ...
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
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

from datasets import Dataset as HFDataset
# packing.py lives in ../utils so that both prepare_data.py and this trainer
# share one copy
_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT / "utils") not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT / "utils"))
from packing import packed_collate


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
            "flash-linear-attention==0.6.0 + fla-core==0.6.0, or set "
            "RWKV7_KERNEL_BACKEND=torch"
        )


def load_packed_dataset(path: str, add_pack_id: bool = True) -> HFDataset:
    """Load a packed JSONL or Parquet file as a memory-mapped HF Dataset."""
    if path.endswith(".parquet"):
        dataset = HFDataset.from_parquet(path)
    else:
        dataset = HFDataset.from_json(path)
    # Keep a stable row index so NaN diagnostics can pinpoint and replay any
    # offending pack offline, whether the input came from Parquet or JSONL.
    if add_pack_id and "pack_id" not in dataset.column_names:
        dataset = dataset.add_column("pack_id", list(range(len(dataset))))
    return dataset


def _is_finite_scalar(value) -> bool:
    if value is None:
        return True
    if isinstance(value, torch.Tensor):
        if hasattr(value, "full_tensor"):
            value = value.full_tensor()
        return bool(torch.isfinite(value).all().item())
    return math.isfinite(float(value))


def _scalar_to_float(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if hasattr(value, "full_tensor"):
            value = value.full_tensor()
        val = float(value.detach().float().item())
    else:
        val = float(value)
    return val if math.isfinite(val) else None


def parse_targets(value: str) -> list[str]:
    targets = [item.strip() for item in value.split(",") if item.strip()]
    if not targets:
        raise argparse.ArgumentTypeError("at least one target module is required")
    return targets


class RouterBiasCallback(TrainerCallback):
    """Aux-loss-free MoE load balancing: nudge the gate bias after each step.

    ``RWKV7MoeForCausalLM.update_router_bias`` is a no-op on dense models, so
    this callback is harmless when training a dense checkpoint.
    """

    def on_step_end(self, args, state, control, model=None, **kwargs):
        update = getattr(model, "update_router_bias", None)
        if callable(update):
            update()
        return control


class PackedSFTTrainer(SFTTrainer):
    """Use RWKV's internal shifted loss instead of TRL's fused-head loss."""

    # ``compute_loss`` returns RWKV7ForCausalLM's per-micro-batch mean loss
    # without dividing by ``num_items_in_batch``; explicitly tell HF Trainer
    # to divide by ``current_gradient_accumulation_steps`` before backward and
    # loss accumulation so both gradients and logged losses are exact.
    loss_is_scaled_for_ga = False

    def __init__(self, *args, step_log: bool = False, max_nan_streak: int = 5, **kwargs):
        self._step_log_enabled = bool(step_log)
        self._max_nan_streak = max(1, int(max_nan_streak))
        self._window_pack_ids: list[int] = []
        self._window_losses: list[torch.Tensor] = []
        self._window_total_tokens: int = 0
        self._window_supervised_tokens: torch.Tensor | None = None
        self._total_tokens: int = 0
        self._total_supervised_tokens: int = 0
        self._nan_steps: int = 0
        self._nan_streak: int = 0
        self._last_log_time: float | None = None
        self._last_log_step: int = 0
        self._step_log_fh = None
        self._nan_log_fh = None
        self._metrics_log_fh = None
        super().__init__(*args, **kwargs)

    @staticmethod
    def _zero_all_grads(model) -> None:
        """Zero all parameter gradients *in place*.

        ``param.grad = None`` is not enough under FSDP2: the sharded gradient
        buffer keeps the NaN and the optimizer still applies it.  Zeroing the
        tensor in place (rather than multiplying by zero) turns the upcoming
        optimizer step into a safe no-op and keeps a bad batch from poisoning
        the weights.
        """
        for param in model.parameters():
            if param.grad is not None:
                param.grad.zero_()

    @staticmethod
    def _rank() -> int:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
        return 0

    def _open_step_log(self):
        if self._step_log_fh is None:
            d = Path(self.args.output_dir) / "step_logs"
            d.mkdir(parents=True, exist_ok=True)
            self._step_log_fh = open(
                d / f"train_steps_rank{self._rank()}.jsonl", "a", encoding="utf-8"
            )
        return self._step_log_fh

    def _open_nan_log(self):
        if self._nan_log_fh is None:
            d = Path(self.args.output_dir) / "step_logs"
            d.mkdir(parents=True, exist_ok=True)
            self._nan_log_fh = open(
                d / f"nan_events_rank{self._rank()}.jsonl", "a", encoding="utf-8"
            )
        return self._nan_log_fh

    def _open_metrics_log(self):
        if self._metrics_log_fh is None:
            out_dir = Path(self.args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            self._metrics_log_fh = open(
                out_dir / "train_log.jsonl", "a", encoding="utf-8"
            )
        return self._metrics_log_fh

    def close_logs(self) -> None:
        for attr in ("_step_log_fh", "_nan_log_fh", "_metrics_log_fh"):
            fh = getattr(self, attr, None)
            if fh is not None:
                try:
                    fh.flush()
                    fh.close()
                finally:
                    setattr(self, attr, None)

    def training_step(self, model, inputs, num_items_in_batch=None):
        if self._last_log_time is None:
            self._last_log_time = time.monotonic()
            self._last_log_step = int(self.state.global_step)

        pack = inputs.get("pack_id")
        if pack is not None:
            pack_id = int(pack.item() if hasattr(pack, "item") else pack)
        else:
            pack_id = -1
        self._window_pack_ids.append(pack_id)

        # Accumulate token counts without forcing a GPU->CPU sync per micro-step.
        self._window_total_tokens += int(inputs["input_ids"].numel())
        sup = (inputs["labels"] != -100).sum()
        if self._window_supervised_tokens is None:
            self._window_supervised_tokens = sup.to(dtype=torch.int64)
        else:
            self._window_supervised_tokens = self._window_supervised_tokens + sup.to(
                device=self._window_supervised_tokens.device, dtype=torch.int64
            )

        loss = super().training_step(model, inputs, num_items_in_batch)
        self._window_losses.append(loss.detach())
        return loss

    def _get_grad_norm(self, model, grad_norm=None):
        """Validate loss & global grad norm once per optimizer step (all ranks).

        Runs right before ``optimizer.step()`` after gradients are synced and
        clipped across ranks.  Checking the single global ``grad_norm`` plus an
        all-reduced bad flag avoids hundreds of per-parameter CUDA syncs per
        micro-batch and prevents single-rank aborts from deadlocking NCCL.
        """
        grad_norm = super()._get_grad_norm(model, grad_norm=grad_norm)

        local_bad_grad = not _is_finite_scalar(grad_norm)
        if self._window_losses:
            stacked_losses = torch.stack(self._window_losses)
            local_bad_loss = not bool(torch.isfinite(stacked_losses).all().item())
        else:
            stacked_losses = None
            local_bad_loss = False
        local_bad = local_bad_loss or local_bad_grad

        any_rank_bad = local_bad
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            device = (
                stacked_losses.device
                if stacked_losses is not None
                else next(model.parameters()).device
            )
            flag = torch.tensor([1 if local_bad else 0], dtype=torch.int32, device=device)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            any_rank_bad = bool(flag.item())

        rank = self._rank()
        next_step = int(self.state.global_step) + 1
        pack_ids = list(self._window_pack_ids)
        ga_steps = max(1, int(getattr(self, "current_gradient_accumulation_steps", 1)))

        if any_rank_bad:
            self._nan_steps += 1
            self._nan_streak += 1
            self._zero_all_grads(model)
            kind = "loss" if local_bad_loss else ("grad" if local_bad_grad else "peer")
            if local_bad or rank == 0:
                losses_list = (
                    [
                        (float(v) * ga_steps if math.isfinite(float(v)) else None)
                        for v in stacked_losses.float().cpu().tolist()
                    ]
                    if stacked_losses is not None
                    else []
                )
                fh = self._open_nan_log()
                fh.write(
                    json.dumps(
                        {
                            "step": next_step,
                            "rank": rank,
                            "kind": kind,
                            "pack_ids": pack_ids,
                            "losses": losses_list,
                            "grad_norm": _scalar_to_float(grad_norm),
                            "nan_steps": self._nan_steps,
                            "nan_streak": self._nan_streak,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                fh.flush()
                if self._nan_steps <= 5 or self._nan_steps % 50 == 0:
                    print(
                        f"[nan-guard] non-finite {kind}, optimizer step zeroed "
                        f"({self._nan_steps} total, streak={self._nan_streak}) "
                        f"step={next_step} rank={rank} pack_ids={pack_ids}",
                        flush=True,
                    )
            if self._nan_streak >= self._max_nan_streak:
                self.close_logs()
                raise RuntimeError(
                    f"{self._nan_streak} consecutive non-finite optimizer steps: "
                    "the weights are likely NaN, stopping instead of burning GPU time"
                )
        else:
            self._nan_streak = 0

        if self._step_log_enabled:
            losses_list = (
                [
                    (float(v) * ga_steps if math.isfinite(float(v)) else None)
                    for v in stacked_losses.float().cpu().tolist()
                ]
                if stacked_losses is not None
                else []
            )
            fh = self._open_step_log()
            fh.write(
                json.dumps(
                    {
                        "step": next_step,
                        "rank": rank,
                        "pack_ids": pack_ids,
                        "losses": losses_list,
                        "grad_norm": _scalar_to_float(grad_norm),
                        "nan": bool(any_rank_bad),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if any_rank_bad or (
                self.args.logging_steps > 0 and next_step % self.args.logging_steps == 0
            ):
                fh.flush()

        self._window_pack_ids.clear()
        self._window_losses.clear()
        return grad_norm

    def log(self, logs, start_time=None):
        """Attach throughput, token utilization, memory, and NaN counters."""
        logs = dict(logs)
        is_train_step_log = "loss" in logs and "eval_loss" not in logs
        if is_train_step_log:
            now = time.monotonic()
            dt = max(now - (self._last_log_time or now), 1e-6)
            steps_delta = max(int(self.state.global_step) - self._last_log_step, 1)

            sup_val = (
                int(self._window_supervised_tokens.item())
                if self._window_supervised_tokens is not None
                else 0
            )
            tot_val = int(self._window_total_tokens)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                device = (
                    self._window_supervised_tokens.device
                    if self._window_supervised_tokens is not None
                    else self.args.device
                )
                counts = torch.tensor([tot_val, sup_val], dtype=torch.int64, device=device)
                torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
                tot_val, sup_val = int(counts[0].item()), int(counts[1].item())

            self._total_tokens += tot_val
            self._total_supervised_tokens += sup_val
            self._window_total_tokens = 0
            self._window_supervised_tokens = None
            self._last_log_time = now
            self._last_log_step = int(self.state.global_step)

            if tot_val > 0:
                logs["train_tokens_per_s"] = round(tot_val / dt, 1)
                logs["supervised_tokens_per_s"] = round(sup_val / dt, 1)
                logs["supervised_ratio"] = round(sup_val / tot_val, 4)
            logs["step_time_s"] = round(dt / steps_delta, 3)
            logs["total_tokens"] = self._total_tokens
            logs["total_supervised_tokens"] = self._total_supervised_tokens
            logs["nan_steps"] = self._nan_steps
            if torch.cuda.is_available():
                logs["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if self.optimizer is not None:
                for group in self.optimizer.param_groups:
                    if group.get("name") == "emb_head":
                        logs["emb_head_lr"] = float(group["lr"])
                        break

        super().log(logs, start_time)

        if self.is_world_process_zero():
            record = {"step": int(self.state.global_step), **logs}
            fh = self._open_metrics_log()
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

    def create_optimizer(self):
        """Optionally give emb/head their own learning rate.

        The embedding matrix and lm_head are the most sensitive tensors when
        new special-token rows are trained.  If ``--emb-head-lr`` is set, they
        get that smaller LR while all other trainable parameters keep
        ``--learning-rate``.  Standard decay / no-decay grouping is preserved.
        """
        emb_head_lr = getattr(self.args, "emb_head_lr", None)
        if self.optimizer is not None or emb_head_lr is None:
            return super().create_optimizer()

        opt_model = self.model
        decay_parameters = set(self.get_decay_parameter_names(opt_model))
        other_decay, other_no_decay = [], []
        special_decay, special_no_decay = [], []
        for name, param in opt_model.named_parameters():
            if not param.requires_grad:
                continue
            is_decay = name in decay_parameters
            # modules_to_save wraps them as
            # ``...embeddings.modules_to_save.default.weight``; match by name.
            if "embeddings" in name or "lm_head" in name:
                (special_decay if is_decay else special_no_decay).append(param)
            else:
                (other_decay if is_decay else other_no_decay).append(param)
        if not special_decay and not special_no_decay:
            return super().create_optimizer()

        param_groups = []
        if other_decay:
            param_groups.append({
                "name": "main_decay",
                "params": other_decay,
                "lr": self.args.learning_rate,
                "weight_decay": self.args.weight_decay,
            })
        if other_no_decay:
            param_groups.append({
                "name": "main_no_decay",
                "params": other_no_decay,
                "lr": self.args.learning_rate,
                "weight_decay": 0.0,
            })
        if special_decay:
            param_groups.append({
                "name": "emb_head",
                "params": special_decay,
                "lr": float(emb_head_lr),
                "weight_decay": self.args.weight_decay,
            })
        if special_no_decay:
            param_groups.append({
                "name": "emb_head_no_decay" if special_decay else "emb_head",
                "params": special_no_decay,
                "lr": float(emb_head_lr),
                "weight_decay": 0.0,
            })

        self.optimizer = torch.optim.AdamW(
            param_groups,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon,
        )
        if self.is_world_process_zero():
            n_other = len(other_decay) + len(other_no_decay)
            n_special = len(special_decay) + len(special_no_decay)
            print(
                f"[optim] {n_other} base/LoRA tensors @ {self.args.learning_rate}, "
                f"{n_special} emb/head tensors @ {emb_head_lr} "
                f"(wd={self.args.weight_decay})",
                flush=True,
            )
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            labels=inputs["labels"],
            seq_lens=inputs["seq_lens"],
            use_cache=False,
        )
        loss = outputs.loss
        if loss is None:
            raise RuntimeError("RWKV7ForCausalLM did not return a loss")
        return (loss, outputs) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--pack-len", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=0,
                        help="linear warmup steps before the LR schedule starts")
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--min-lr-rate", type=float, default=0.1,
                        help="final LR as a fraction of peak (cosine_with_min_lr)")
    parser.add_argument("--seed", type=int, default=42,
                        help="sampler / init seed; fixed so a run is reproducible")
    parser.add_argument("--train-sampling-strategy", default="random",
                        choices=["random", "sequential"],
                        help="sequential reads the packed file in file order; use "
                             "after utils/shuffle_packs.py to make steps replayable")
    parser.add_argument("--lr-scheduler-type", default="linear",
                        choices=["linear", "constant", "cosine", "constant_with_warmup",
                                  "cosine_with_min_lr"])
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--resume-from-checkpoint", default=None,
                        help="checkpoint directory to resume from")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-targets", type=parse_targets, default="r_proj,k_proj,v_proj,o_proj,key,value")
    parser.add_argument(
        "--train-emb-head",
        action="store_true",
        help="also train the embedding matrix and lm_head (new special-token rows "
        "start at zero, so they must be trained for ChatML to work)",
    )
    parser.add_argument("--full", action="store_true", help="full SFT instead of LoRA")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="recompute block activations in backward (needed for 32k context)")
    parser.add_argument(
        "--router-bias-update",
        action="store_true",
        help="call model.update_router_bias() after every optimizer step (MoE)",
    )
    parser.add_argument("--save-only-model", action="store_true",
                        help="skip optimizer.bin (full FT checkpoints are ~30 GB with it)")
    parser.add_argument("--emb-head-lr", type=float, default=None,
                        help="separate LR for the embedding matrix and lm_head; "
                             "unset keeps the normal optimizer LR")
    parser.add_argument("--init-seed", type=int, default=42,
                        help="weight-init seed (the data/sampler seed is --seed)")
    parser.add_argument("--max-nan-streak", type=int, default=5,
                        help="abort after this many consecutive non-finite optimizer steps")
    parser.add_argument("--step-log", action="store_true",
                        help="also write per-rank optimizer-step pack_id logs under step_logs/")
    parser.add_argument("--swanlab", action="store_true", help="log to SwanLab")
    parser.add_argument("--swanlab-project", default="rwkv7-packed")
    parser.add_argument("--swanlab-run", default=None)
    parser.add_argument(
        "--swanlab-mode",
        default="online",
        choices=["online", "offline", "local", "disabled"],
    )
    args = parser.parse_args()

    os.environ.setdefault("RWKV7_KERNEL_BACKEND", "fla")
    check_backend()

    torch.manual_seed(args.init_seed)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    model.config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
    )
    # A ChatML checkpoint ships pad = <|endoftext|> (id 0) and eos =
    # <|im_end|>.  Overwriting pad with eos teaches nothing but breaks batched
    # inference later, so only fall back when the tokenizer has no pad.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # TRL 1.18 only accepts datasets.Dataset / IterableDataset, not a plain
    # torch Dataset, so the packed rows are loaded through arrow (memory-mapped).
    train_dataset = load_packed_dataset(args.train_file, add_pack_id=True)
    eval_dataset = (
        load_packed_dataset(args.val_file, add_pack_id=False)
        if args.val_file else None
    )

    peft_config = None
    if not args.full:
        modules_to_save = ["embeddings", "lm_head"] if args.train_emb_head else None
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            target_modules=args.lora_targets,
            modules_to_save=modules_to_save,
            task_type="CAUSAL_LM",
        )

    callbacks = []
    if args.router_bias_update:
        callbacks.append(RouterBiasCallback())
    if args.swanlab and args.swanlab_mode != "disabled":
        from swanlab.integration.transformers import SwanLabCallback

        callbacks.append(
            SwanLabCallback(
                project=args.swanlab_project,
                experiment_name=args.swanlab_run,
                mode=args.swanlab_mode,
            )
        )

    warmup_steps = args.warmup_steps
    if warmup_steps <= 0 and args.warmup_ratio > 0:
        warmup_steps = max(1, int(args.warmup_ratio * args.max_steps))
    config = SFTConfig(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        adam_beta1=0.9,
        adam_beta2=0.95,
        max_grad_norm=args.max_grad_norm,
        lr_scheduler_type=args.lr_scheduler_type,
        lr_scheduler_kwargs=(
            {"min_lr_rate": args.min_lr_rate}
            if args.lr_scheduler_type == "cosine_with_min_lr" else None
        ),
        warmup_steps=warmup_steps,
        bf16=True,
        seed=args.seed,
        data_seed=args.seed,
        train_sampling_strategy=args.train_sampling_strategy,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        logging_steps=args.logging_steps,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_only_model=args.save_only_model,
        report_to="none",
        max_length=args.pack_len,
        packing=False,
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        dataloader_drop_last=True,
        use_liger_kernel=False,
    )

    config.emb_head_lr = args.emb_head_lr

    trainer = PackedSFTTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        data_collator=packed_collate,
        callbacks=callbacks,
        step_log=args.step_log,
        max_nan_streak=args.max_nan_streak,
    )
    if trainer.is_world_process_zero():
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.output_dir) / "args.json").write_text(
            json.dumps(vars(args), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    try:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
        trainer.save_model(args.output_dir)
        if trainer.processing_class is not None and trainer.is_world_process_zero():
            trainer.processing_class.save_pretrained(args.output_dir)
    finally:
        trainer.close_logs()
    if trainer.is_world_process_zero():
        print("PACKED_TRAIN_OK", trainer.state.global_step, flush=True)
        print(Path(args.output_dir).resolve(), flush=True)


if __name__ == "__main__":
    main()
