"""CPU-only tests for packing, target construction and lazy JSONL loading."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "utils"))

from packing import (PackedDataset, build_targets, pack_examples,
                     packed_collate)  # noqa: E402


def test_pack_examples_pads_and_records_segments():
    examples = [([1, 2], [-100, 7]), ([3], [3])]
    rows = pack_examples(examples, pack_len=8, pad_id=0)

    assert len(rows) == 1
    row = rows[0]
    assert row["input_ids"] == [1, 2, 3, 0, 0, 0, 0, 0]
    assert row["labels"] == [-100, 7, 3, -100, -100, -100, -100, -100]
    assert row["seq_lens"] == [2, 1, 5]
    assert sum(row["seq_lens"]) == len(row["input_ids"])


def test_pack_examples_truncates_long_example():
    rows = pack_examples([([1, 2, 3, 4, 5], [-100, 2, 3, 4, 5])],
                         pack_len=4, pad_id=0)
    assert rows[0]["input_ids"] == [1, 2, 3, 4]
    assert rows[0]["seq_lens"] == [4]


def test_pack_examples_uses_tokenizer_pad_id():
    rows = pack_examples([([1], [1])], pack_len=3, pad_id=42)
    assert rows[0]["input_ids"] == [1, 42, 42]


def test_build_targets_flat_window():
    ids = torch.tensor([[10, 11, 12, 13]])
    labels = torch.tensor([[10, 11, 12, 13]])
    seq_lens = torch.tensor([[4]])

    targets = build_targets(ids, labels, seq_lens, depth=2,
                            boundary_margin=0)
    assert targets.tolist() == [[11, 12, 13]]


def test_build_targets_packed_segments_mask_edges():
    ids = torch.tensor([[10, 11, 12, 13]])
    labels = torch.tensor([[10, 11, 12, 13]])
    seq_lens = torch.tensor([[2, 2]])

    no_margin = build_targets(ids, labels, seq_lens, depth=1,
                              boundary_margin=0)
    assert no_margin.tolist() == [[11, -100, 13]]

    masked = build_targets(ids, labels, seq_lens, depth=1,
                           boundary_margin=1)
    assert masked.tolist() == [[-100, -100, -100]]


def test_packed_dataset_is_lazy_and_picklable(tmp_path):
    path = tmp_path / "packed.jsonl"
    rows = [
        {"input_ids": [1, 2], "labels": [-100, 2], "seq_lens": [2]},
        {"input_ids": [3, 4], "labels": [-100, 4], "seq_lens": [2]},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                    encoding="utf-8")

    dataset = PackedDataset(path)
    assert len(dataset) == 2
    assert dataset[1]["input_ids"] == [3, 4]

    # DataLoader workers pickle the dataset; the file handle must not be
    # inherited through the pickle.
    clone = pickle.loads(pickle.dumps(dataset))
    assert clone[0]["labels"] == [-100, 2]


def test_packed_collate_adds_batch_dimension():
    item = {"input_ids": [1, 2, 3], "labels": [-100, 2, 3],
            "seq_lens": [3], "pack_id": 7}
    batch = packed_collate([item])
    assert batch["input_ids"].shape == (1, 3)
    assert batch["attention_mask"].tolist() == [[1, 1, 1]]
    assert batch["pack_id"] == 7
