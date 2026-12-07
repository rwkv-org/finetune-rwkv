"""CPU-only tests for PackedSFTTrainer, monitoring, NaN guard, and loaders."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch import nn
from transformers import PretrainedConfig, PreTrainedTokenizerBase
from trl import SFTConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "utils"))

from packing import packed_collate  # noqa: E402
from train_packed import PackedSFTTrainer, load_packed_dataset  # noqa: E402
from verify_packing import _load_row  # noqa: E402


class DummyTokenizer(PreTrainedTokenizerBase):
    def __init__(self):
        super().__init__(pad_token="<pad>", eos_token="<eos>", padding_side="right")
        self._vocab = {"<pad>": 0, "<eos>": 1}

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def _convert_token_to_id(self, token: str) -> int:
        return self._vocab.get(token, 0)

    def _convert_id_to_token(self, index: int) -> str:
        return "<eos>" if index == 1 else "<pad>"

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self._convert_token_to_id(tokens)
        return [self._convert_token_to_id(t) for t in tokens]

    def save_vocabulary(self, save_directory, filename_prefix=None):
        return ()


class DummyCausalLM(nn.Module):
    """Minimal RWKV-like model accepting ``seq_lens`` and ``accepts_loss_kwargs``."""

    accepts_loss_kwargs = True

    def __init__(self, vocab: int = 32, hidden: int = 8, nan_on_first_token: set[int] | None = None):
        super().__init__()
        self.embeddings = nn.Embedding(vocab, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.config = PretrainedConfig(use_cache=False, _name_or_path="dummy")
        self.nan_on_first_token = set(nan_on_first_token or ())
        self.recorded_losses: list[float] = []

    def add_model_tags(self, tags):
        pass

    def forward(self, input_ids, attention_mask=None, labels=None, seq_lens=None, use_cache=False, **kwargs):
        x = self.proj(self.norm(self.embeddings(input_ids)))
        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
            shift_labels = labels[:, 1:].reshape(-1)
            loss = nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
            if int(input_ids[0, 0].item()) in self.nan_on_first_token:
                loss = loss * float("nan")
            elif self.training:
                self.recorded_losses.append(float(loss.detach().item()))
        return SimpleNamespace(loss=loss, logits=logits)


def _write_packed_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def _make_rows(count: int, seq_len: int = 6) -> list[dict]:
    rows = []
    for i in range(count):
        ids = [(i % 20) + 1] + [((i + j) % 25) + 1 for j in range(1, seq_len)]
        labels = [-100, -100] + ids[2:]
        rows.append({"input_ids": ids, "labels": labels, "seq_lens": [seq_len]})
    return rows


def test_load_packed_dataset_jsonl_and_parquet(tmp_path):
    rows = _make_rows(3)
    jsonl_path = tmp_path / "data.jsonl"
    _write_packed_jsonl(jsonl_path, rows)

    ds_json = load_packed_dataset(str(jsonl_path), add_pack_id=True)
    assert len(ds_json) == 3
    assert ds_json["pack_id"] == [0, 1, 2]

    pq_path = tmp_path / "data.parquet"
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, pq_path)

    ds_pq = load_packed_dataset(str(pq_path), add_pack_id=True)
    assert len(ds_pq) == 3
    assert ds_pq["pack_id"] == [0, 1, 2]


def test_verify_packing_load_row_jsonl_and_parquet(tmp_path):
    rows = _make_rows(4)
    jsonl_path = tmp_path / "data.jsonl"
    _write_packed_jsonl(jsonl_path, rows)
    assert _load_row(str(jsonl_path), 2) == rows[2]

    pq_path = tmp_path / "data.parquet"
    pq.write_table(pa.Table.from_pylist(rows), pq_path)
    assert _load_row(str(pq_path), 3) == rows[3]

    with pytest.raises(IndexError):
        _load_row(str(jsonl_path), 10)


def test_ga_loss_scaling_and_monitoring_metrics(tmp_path):
    torch.manual_seed(0)
    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "val.jsonl"
    _write_packed_jsonl(train_path, _make_rows(12, seq_len=8))
    _write_packed_jsonl(val_path, _make_rows(2, seq_len=8))

    train_ds = load_packed_dataset(str(train_path), add_pack_id=True)
    val_ds = load_packed_dataset(str(val_path), add_pack_id=False)

    model = DummyCausalLM()
    out_dir = tmp_path / "out"
    config = SFTConfig(
        output_dir=str(out_dir),
        max_steps=2,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=3,
        learning_rate=1e-3,
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=2,
        save_strategy="no",
        report_to="none",
        use_cpu=True,
        bf16=False,
        fp16=False,
        gradient_checkpointing=False,
        seed=0,
        data_seed=0,
        train_sampling_strategy="sequential",
        packing=False,
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        dataloader_drop_last=True,
        use_liger_kernel=False,
    )
    trainer = PackedSFTTrainer(
        model=model,
        args=config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=DummyTokenizer(),
        data_collator=packed_collate,
        step_log=True,
    )
    try:
        train_output = trainer.train()
    finally:
        trainer.close_logs()

    assert len(model.recorded_losses) == 6
    step1_expected = sum(model.recorded_losses[:3]) / 3.0
    step2_expected = sum(model.recorded_losses[3:6]) / 3.0

    log_lines = [
        json.loads(line)
        for line in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    train_logs = [row for row in log_lines if "loss" in row and "eval_loss" not in row]
    eval_logs = [row for row in log_lines if "eval_loss" in row]

    assert len(train_logs) == 2
    assert len(eval_logs) == 1
    assert train_logs[0]["loss"] == pytest.approx(step1_expected, rel=1e-4)
    assert train_logs[1]["loss"] == pytest.approx(step2_expected, rel=1e-4)
    assert train_output.training_loss == pytest.approx(
        (step1_expected + step2_expected) / 2.0, rel=1e-4
    )

    # Monitoring metrics are populated and exact (8 tokens/row, 6 supervised/row, 3 rows/step).
    assert train_logs[0]["total_tokens"] == 24
    assert train_logs[0]["total_supervised_tokens"] == 18
    assert train_logs[0]["supervised_ratio"] == pytest.approx(0.75, abs=1e-4)
    assert train_logs[0]["train_tokens_per_s"] > 0
    assert train_logs[0]["supervised_tokens_per_s"] > 0
    assert train_logs[0]["nan_steps"] == 0

    step_log_lines = [
        json.loads(line)
        for line in (out_dir / "step_logs" / "train_steps_rank0.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(step_log_lines) == 2
    assert step_log_lines[0]["pack_ids"] == [0, 1, 2]
    assert step_log_lines[1]["pack_ids"] == [3, 4, 5]


def test_nan_guard_zeroes_grads_logs_pack_ids_and_aborts_on_streak(tmp_path):
    torch.manual_seed(0)
    train_path = tmp_path / "train.jsonl"
    # Row 0 triggers NaN (first token == 1), rows 1..5 are clean.
    _write_packed_jsonl(train_path, _make_rows(6, seq_len=6))
    train_ds = load_packed_dataset(str(train_path), add_pack_id=True)

    model = DummyCausalLM(nan_on_first_token={1})
    out_dir = tmp_path / "out_recover"
    config = SFTConfig(
        output_dir=str(out_dir),
        max_steps=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-2,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        use_cpu=True,
        bf16=False,
        fp16=False,
        gradient_checkpointing=False,
        seed=0,
        data_seed=0,
        train_sampling_strategy="sequential",
        packing=False,
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        dataloader_drop_last=True,
        use_liger_kernel=False,
    )
    trainer = PackedSFTTrainer(
        model=model,
        args=config,
        train_dataset=train_ds,
        processing_class=DummyTokenizer(),
        data_collator=packed_collate,
        max_nan_streak=3,
    )
    try:
        trainer.train()
    finally:
        trainer.close_logs()

    assert trainer._nan_steps == 1
    assert trainer._nan_streak == 0
    assert all(torch.isfinite(p).all() for p in model.parameters())

    nan_events = [
        json.loads(line)
        for line in (out_dir / "step_logs" / "nan_events_rank0.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(nan_events) == 1
    assert nan_events[0]["step"] == 1
    assert nan_events[0]["pack_ids"] == [0]

    # Now verify consecutive NaN steps abort cleanly.
    bad_model = DummyCausalLM(nan_on_first_token={1, 2, 3})
    out_dir_abort = tmp_path / "out_abort"
    config_abort = SFTConfig(
        output_dir=str(out_dir_abort),
        max_steps=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-2,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        use_cpu=True,
        bf16=False,
        fp16=False,
        gradient_checkpointing=False,
        seed=0,
        data_seed=0,
        train_sampling_strategy="sequential",
        packing=False,
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        dataloader_drop_last=True,
        use_liger_kernel=False,
    )
    abort_trainer = PackedSFTTrainer(
        model=bad_model,
        args=config_abort,
        train_dataset=train_ds,
        processing_class=DummyTokenizer(),
        data_collator=packed_collate,
        max_nan_streak=2,
    )
    with pytest.raises(RuntimeError, match="2 consecutive non-finite optimizer steps"):
        try:
            abort_trainer.train()
        finally:
            abort_trainer.close_logs()
    assert abort_trainer._nan_log_fh is None


def test_create_optimizer_emb_head_lr_preserves_no_decay(tmp_path):
    torch.manual_seed(0)
    train_path = tmp_path / "train.jsonl"
    _write_packed_jsonl(train_path, _make_rows(2, seq_len=6))
    train_ds = load_packed_dataset(str(train_path), add_pack_id=True)

    model = DummyCausalLM()
    out_dir = tmp_path / "out_optim"
    config = SFTConfig(
        output_dir=str(out_dir),
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-3,
        weight_decay=0.05,
        adam_beta1=0.9,
        adam_beta2=0.95,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        use_cpu=True,
        bf16=False,
        fp16=False,
        gradient_checkpointing=False,
        packing=False,
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        dataloader_drop_last=True,
        use_liger_kernel=False,
    )
    config.emb_head_lr = 2e-4

    trainer = PackedSFTTrainer(
        model=model,
        args=config,
        train_dataset=train_ds,
        processing_class=DummyTokenizer(),
        data_collator=packed_collate,
    )
    optim = trainer.create_optimizer()
    by_name = {g["name"]: g for g in optim.param_groups}

    assert by_name["main_decay"]["lr"] == pytest.approx(1e-3)
    assert by_name["main_decay"]["weight_decay"] == pytest.approx(0.05)
    assert by_name["main_no_decay"]["lr"] == pytest.approx(1e-3)
    assert by_name["main_no_decay"]["weight_decay"] == pytest.approx(0.0)
    assert by_name["emb_head"]["lr"] == pytest.approx(2e-4)
    assert by_name["emb_head"]["weight_decay"] == pytest.approx(0.05)

    # LayerNorm weight/bias and Linear bias must be in main_no_decay.
    no_decay_ids = {id(p) for p in by_name["main_no_decay"]["params"]}
    assert id(model.norm.weight) in no_decay_ids
    assert id(model.norm.bias) in no_decay_ids
    assert id(model.proj.bias) in no_decay_ids

    try:
        trainer.train()
    finally:
        trainer.close_logs()

    logs = [
        json.loads(line)
        for line in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    train_logs = [row for row in logs if "loss" in row and "eval_loss" not in row]
    assert "emb_head_lr" in train_logs[0]
