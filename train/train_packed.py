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
import json
import sys
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

from datasets import Dataset as HFDataset
# packing.py lives in ../utils so that both prepare_data.py and this trainer
# share one copy
_PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PKG_ROOT / "utils"))
from packing import packed_collate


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

    def _zero_bad_grads(self, model):
        """Zero non-finite gradients *in place*.

        ``param.grad = None`` is not enough under FSDP2: the sharded gradient
        buffer keeps the NaN and the optimizer still applies it.  Zeroing the
        tensor in place (rather than multiplying by zero) makes that optimizer
        step a no-op and keeps a single bad batch from poisoning the weights.
        """
        for param in model.parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                param.grad.zero_()

    def _step_log_path(self):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        d = Path(self.args.output_dir) / "step_logs"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"train_steps_rank{rank}.jsonl"

    def _write_step_log(self, record):
        if getattr(self, "_log_fh", None) is None:
            self._log_fh = open(self._step_log_path(), "a", encoding="utf-8")
        self._log_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._log_fh.flush()

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        bad_loss = not torch.isfinite(loss).all()
        bad_grad = False
        for param in model.parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                bad_grad = True
                break
        pack = inputs.get("pack_id")
        pack = int(pack.item() if hasattr(pack, "item") else pack) if pack is not None else -1
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self._write_step_log({
            "step": int(self.state.global_step),
            "rank": rank,
            "pack_id": pack,
            "loss": float(loss.detach().float().cpu()) if torch.isfinite(loss).all() else None,
            "nan": bool(bad_loss or bad_grad),
        })
        if bad_loss or bad_grad:
            self._nan_batches = getattr(self, "_nan_batches", 0) + 1
            self._nan_streak = getattr(self, "_nan_streak", 0) + 1
            self._zero_bad_grads(model)
            if self._nan_streak >= 5:
                raise RuntimeError(
                    f"{self._nan_streak} consecutive non-finite batches: the "
                    "weights are already NaN, stop instead of burning GPU time"
                )
            if self._nan_batches <= 5 or self._nan_batches % 50 == 0:
                kind = "loss" if bad_loss else "grad"
                print(f"[nan-guard] non-finite {kind}, step skipped "
                      f"({self._nan_batches} total) rank={rank} pack_id={pack}",
                      flush=True)
            return torch.zeros_like(loss)
        self._nan_streak = 0
        return loss

    def log(self, logs, start_time=None):
        """Report the mean loss, not the sum over gradient-accumulation micro-steps.

        Transformers logs ``tr_loss`` accumulated over every micro-step while
        dividing by the optimizer step count, so with accum=N the logged value
        is N times the true loss.  Divide it back for readability.
        """
        if "loss" in logs and self.args.gradient_accumulation_steps > 1:
            logs = dict(logs)
            logs["loss"] = logs["loss"] / self.args.gradient_accumulation_steps
        return super().log(logs, start_time)

    def create_optimizer(self):
        """Optionally give emb/head their own learning rate.

        The embedding matrix and lm_head are the most sensitive tensors when
        new special-token rows are trained.  If ``--emb-head-lr`` is set, they
        get that smaller LR while LoRA parameters keep ``--learning-rate``.
        """
        emb_head_lr = getattr(self.args, "emb_head_lr", None)
        if self.optimizer is not None or emb_head_lr is None:
            return super().create_optimizer()
        special, other = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            # modules_to_save wraps them as
            # ``...embeddings.modules_to_save.default.weight``; match by name.
            if "embeddings" in name or "lm_head" in name:
                special.append(param)
            else:
                other.append(param)
        if not special:
            return super().create_optimizer()
        self.optimizer = torch.optim.AdamW(
            [
                {"params": other, "lr": self.args.learning_rate},
                {"params": special, "lr": float(emb_head_lr)},
            ],
            betas=(0.9, 0.95),
            weight_decay=self.args.weight_decay,
        )
        print(f"[optim] {len(other)} LoRA tensors @ {self.args.learning_rate}, "
              f"{len(special)} emb/head tensors @ {emb_head_lr}", flush=True)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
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
    parser.add_argument("--swanlab", action="store_true", help="log to SwanLab")
    parser.add_argument("--swanlab-project", default="rwkv7-packed")
    parser.add_argument("--swanlab-run", default=None)
    parser.add_argument(
        "--swanlab-mode",
        default="online",
        choices=["online", "offline", "local", "disabled"],
    )
    args = parser.parse_args()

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
    if args.train_file.endswith(".parquet"):
        train_dataset = HFDataset.from_parquet(args.train_file)
        # Shuffling hides which pack produced a NaN; keep the row index so the
        # guard can print it and the offending pack can be replayed offline.
        if "pack_id" not in train_dataset.column_names:
            train_dataset = train_dataset.add_column(
                "pack_id", list(range(len(train_dataset)))
            )
    else:
        train_dataset = HFDataset.from_json(args.train_file)
    eval_dataset = HFDataset.from_json(args.val_file) if args.val_file else None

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
    if args.swanlab:
        from swanlab.integration.transformers import SwanLabCallback

        callbacks.append(
            SwanLabCallback(
                project=args.swanlab_project,
                experiment_name=args.swanlab_run,
                mode=args.swanlab_mode,
            )
        )

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / "args.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False)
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
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    trainer.save_model(args.output_dir)
    if trainer.processing_class is not None:
        trainer.processing_class.save_pretrained(args.output_dir)
    log_fh = getattr(trainer, "_log_fh", None)
    if log_fh is not None:
        log_fh.close()
    print("PACKED_TRAIN_OK", trainer.state.global_step)
    print(Path(args.output_dir).resolve())


if __name__ == "__main__":
    main()
