"""Packing helpers shared by SFT data prep and MTP training.

`pack_examples` builds fixed-length SFT rows; `PackedDataset` / `collate` load
them; `build_targets` shifts labels and masks packed-segment boundaries for
every MTP draft depth.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from binidx import MMapIndexedDataset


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



class BinidxWindowDataset(Dataset):
    """Flat 2048-token windows from a Megatron ``.bin/.idx`` stream.

    This mirrors RWKV-PEFT's ``MMapIndexedDataset.pad``: a window starts at a
    document and continues into following documents.  Labels are the input
    tokens themselves; ``build_targets`` shifts them by one, so every token is
    a training target (no assistant mask).
    """

    def __init__(self, path: str, ctx_len: int = 2048, limit_docs: int = 0):
        self.data = MMapIndexedDataset(path)
        if limit_docs:
            self.data.head(limit_docs)
        self.ctx_len = ctx_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        window, _ = self.data.pad(idx, self.ctx_len + 1)
        ids = window[:-1].astype(int).tolist()
        return {"input_ids": ids, "labels": list(ids), "seq_lens": [self.ctx_len]}


class MixtureBinidxDataset(Dataset):
    """Weighted mixture of binidx streams without physically duplicating data.

    Each index is deterministically assigned to a source and a document; a
    sample is that document's flat 2048-token window.  Weights therefore apply
    to windows (equal token counts per sample).
    """

    def __init__(self, sources: list[dict], total_docs: int,
                 seed: int = 20261114, ctx_len: int = 2048):
        if total_docs <= 0:
            raise ValueError("total_docs must be positive")
        self.sources = [
            BinidxWindowDataset(item["path"], ctx_len) for item in sources
        ]
        weights = np.asarray([float(item["weight"]) for item in sources],
                             dtype=np.float64)
        if weights.sum() <= 0:
            raise ValueError("mixture weights must sum to a positive value")
        weights /= weights.sum()
        rng = np.random.default_rng(seed)
        assigned = rng.choice(len(self.sources), size=total_docs, p=weights)
        docs = np.empty(total_docs, dtype=np.int64)
        counts = []
        for i, source in enumerate(self.sources):
            mask = assigned == i
            counts.append(int(mask.sum()))
            docs[mask] = rng.integers(0, len(source), size=int(mask.sum()))
        self.assigned = assigned.astype(np.int16)
        self.docs = docs
        self.source_counts = counts

    def __len__(self):
        return len(self.assigned)

    def __getitem__(self, idx):
        source = self.sources[int(self.assigned[idx])]
        return source[int(self.docs[idx])]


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
    segment.  For a flat binidx window (one 2048-token segment) pass 0, which
    matches RWKV-PEFT's flat stream and keeps every available target.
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


def pack_examples(examples, pack_len, pad_id: int = 0):
    packs = []
    current = []
    current_len = 0

    for ids, labels in examples:
        if len(ids) > pack_len:
            ids, labels = truncate_example(ids, labels, pack_len)
        if current and current_len + len(ids) > pack_len:
            packs.append(current)
            current = []
            current_len = 0
        current.append((ids, labels))
        current_len += len(ids)
    if current:
        packs.append(current)

    rows = []
    for pieces in packs:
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
            continue
        rows.append({"input_ids": ids, "labels": labels, "seq_lens": seq_lens})
    return rows
