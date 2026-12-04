"""Packing helpers shared by SFT data preparation and MTP training.

``iter_packs`` / ``pack_examples`` build fixed-length SFT rows; ``PackedDataset``
and ``collate`` load them; ``build_targets`` shifts labels and masks packed
segment boundaries for every MTP draft depth.
"""

from __future__ import annotations

import json
import os

import torch
from torch.utils.data import Dataset


class PackedDataset(Dataset):
    """Random access to a packed JSONL file without loading it into RAM.

    A packed row can be large (``pack_len`` tokens of ``input_ids`` and
    ``labels``), so a multi-GB training file must not be materialised as a list
    of Python objects.  This keeps one byte offset per row and reads a single
    line on demand; each DataLoader worker opens its own file handle.
    """

    def __init__(self, path: str):
        self.path = str(path)
        self.offsets: list[int] = []
        with open(self.path, "rb") as handle:
            offset = 0
            for line in handle:
                if line.strip():
                    self.offsets.append(offset)
                offset += len(line)
        if not self.offsets:
            raise ValueError(f"empty dataset: {path}")
        self._fh = None
        self._pid = None

    def _handle(self):
        pid = os.getpid()
        if self._fh is None or self._pid != pid:
            if self._fh is not None:
                self._fh.close()
            self._fh = open(self.path, "rb")
            self._pid = pid
        return self._fh

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, i):
        handle = self._handle()
        handle.seek(self.offsets[i])
        row = json.loads(handle.readline())
        return {
            "input_ids": row["input_ids"],
            "labels": row["labels"],
            "seq_lens": row["seq_lens"],
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fh"] = None
        state["_pid"] = None
        return state

    def __del__(self):
        handle = getattr(self, "_fh", None)
        if handle is not None:
            handle.close()


def collate(batch):
    max_segments = max(len(item["seq_lens"]) for item in batch)
    seq_lens = [
        list(item["seq_lens"]) + [0] * (max_segments - len(item["seq_lens"]))
        for item in batch
    ]
    return {
        "input_ids": torch.tensor([item["input_ids"] for item in batch],
                                  dtype=torch.long),
        "labels": torch.tensor([item["labels"] for item in batch],
                               dtype=torch.long),
        "seq_lens": torch.tensor(seq_lens, dtype=torch.long),
    }


def packed_collate(batch):
    """SFT collate: one pack per rank, plus a dummy attention mask."""
    if len(batch) != 1:
        raise ValueError(
            "packed RWKV training expects one pack per rank; "
            "use per_device_{train,eval}_batch_size=1"
        )
    item = batch[0]
    out = {
        key: torch.tensor(item[key], dtype=torch.long).unsqueeze(0)
        for key in ("input_ids", "labels", "seq_lens")
    }
    out["attention_mask"] = torch.ones_like(out["input_ids"])
    if "pack_id" in item:
        out["pack_id"] = int(item["pack_id"])
    return out


def build_targets(input_ids, labels, seq_lens, depth: int,
                  boundary_margin: int | None = None):
    """Shift labels by one and mask positions near packed-segment edges.

    ``boundary_margin`` defaults to ``depth`` so no draft crosses a packed
    segment.  For a single full-length segment (for example a plain
    continuation corpus packed as one segment) pass 0 to keep every available
    target.
    """
    margin = depth if boundary_margin is None else boundary_margin
    targets = labels[:, 1:].clone()
    valid = torch.zeros_like(targets, dtype=torch.bool)
    seq_lens = seq_lens.reshape(seq_lens.size(0), -1)
    for b in range(targets.size(0)):
        start = 0
        for length in seq_lens[b].tolist():
            length = int(length)
            if length <= 0:
                continue
            end = start + length
            low = start + margin
            high = min(end - 1, targets.size(1))
            if high > low:
                valid[b, low:high] = True
            start = end
    targets[~valid] = -100
    return targets


def truncate_example(ids, labels, max_len):
    if len(ids) <= max_len:
        return ids, labels
    return ids[:max_len], labels[:max_len]


def _make_pack(pieces, pack_len, pad_id):
    ids, labels, seq_lens = [], [], []
    for piece_ids, piece_labels in pieces:
        ids.extend(piece_ids)
        labels.extend(piece_labels)
        seq_lens.append(len(piece_ids))
    pad = pack_len - len(ids)
    if pad:
        ids.extend([pad_id] * pad)
        labels.extend([-100] * pad)
        seq_lens.append(pad)
    if not any(label != -100 for label in labels):
        return None
    return {"input_ids": ids, "labels": labels, "seq_lens": seq_lens}


def iter_packs(examples, pack_len, pad_id: int = 0):
    """Yield packed rows one at a time (streaming; no full-row list)."""
    current = []
    current_len = 0
    for ids, labels in examples:
        if len(ids) > pack_len:
            ids, labels = truncate_example(ids, labels, pack_len)
        if current and current_len + len(ids) > pack_len:
            row = _make_pack(current, pack_len, pad_id)
            if row is not None:
                yield row
            current = []
            current_len = 0
        current.append((ids, labels))
        current_len += len(ids)
    if current:
        row = _make_pack(current, pack_len, pad_id)
        if row is not None:
            yield row


def pack_examples(examples, pack_len, pad_id: int = 0):
    return list(iter_packs(examples, pack_len, pad_id=pad_id))
