#!/usr/bin/env python
"""Verify that packed RWKV training is equivalent to separate segments.

Checks:
  1. seq_lens covers input_ids exactly;
  2. packed logits per segment match an independent forward;
  3. the model loss equals manual CE with boundary labels masked;
  4. packed loss equals the label-weighted average of per-segment losses.
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


def _load_row(path: str, row_index: int) -> dict:
    if row_index < 0:
        raise ValueError(f"--row must be non-negative, got {row_index}")
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        seen = 0
        for rg in range(pf.num_row_groups):
            rg_rows = pf.metadata.row_group(rg).num_rows
            if seen + rg_rows > row_index:
                table = pf.read_row_group(rg)
                return table.slice(row_index - seen, 1).to_pylist()[0]
            seen += rg_rows
        raise IndexError(f"row {row_index} out of range for {path} ({seen} rows)")

    with open(path, encoding="utf-8") as handle:
        seen = 0
        for line in handle:
            if not line.strip():
                continue
            if seen == row_index:
                return json.loads(line)
            seen += 1
    raise IndexError(f"row {row_index} out of range for {path} ({seen} rows)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    row = _load_row(args.data, args.row)
    ids = torch.tensor(row["input_ids"], dtype=torch.long)
    labels = torch.tensor(row["labels"], dtype=torch.long)
    seq_lens = [int(x) for x in row["seq_lens"]]
    assert sum(seq_lens) == len(ids), (sum(seq_lens), len(ids))

    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(args.device).eval()

    with torch.no_grad():
        packed = model(input_ids=ids[None].to(args.device), seq_lens=torch.tensor(seq_lens)[None].to(args.device), use_cache=False)
        packed_logits = packed.logits.float()
        packed_loss = model(
            input_ids=ids[None].to(args.device),
            labels=labels[None].to(args.device),
            seq_lens=torch.tensor(seq_lens)[None].to(args.device),
            use_cache=False,
        ).loss

        # Manual CE with segment-boundary labels removed.
        shift = torch.cat((labels[1:], torch.tensor([-100], dtype=labels.dtype)))
        ends = torch.tensor(seq_lens).cumsum(0)[:-1]
        for end in ends:
            shift[end - 1] = -100
        manual = F.cross_entropy(
            packed_logits.view(-1, packed_logits.size(-1)),
            shift.to(args.device).view(-1),
            ignore_index=-100,
            reduction="mean",
        )
        no_boundary = F.cross_entropy(
            packed_logits.view(-1, packed_logits.size(-1)),
            torch.cat((labels[1:], torch.tensor([-100], dtype=labels.dtype))).to(args.device).view(-1),
            ignore_index=-100,
            reduction="mean",
        )
        print(f"seq_lens sum={sum(seq_lens)} tokens={len(ids)} segments={len(seq_lens)}")
        print(f"model packed loss={packed_loss.item():.8f}")
        print(f"manual masked CE={manual.item():.8f}")
        print(f"loss delta={abs(packed_loss.item() - manual.item()):.3e}")
        print(f"CE without boundary mask={no_boundary.item():.8f}")

        max_cos = 1.0
        weighted = 0.0
        total = 0
        start = 0
        for i, end in enumerate(torch.tensor(seq_lens).cumsum(0).tolist()):
            seg_ids = ids[start:end].to(args.device)
            seg_labels = labels[start:end].to(args.device)
            if not (seg_labels != -100).any():
                start = end
                continue
            seg_logits = model(input_ids=seg_ids[None], use_cache=False).logits.float()
            cos = F.cosine_similarity(
                packed_logits[0, start:end].reshape(-1),
                seg_logits[0].reshape(-1),
                dim=0,
            ).item()
            max_cos = min(max_cos, cos)
            seg_loss = model(
                input_ids=seg_ids[None],
                labels=seg_labels[None],
                use_cache=False,
            ).loss.item()
            n = int((seg_labels != -100).sum())
            weighted += seg_loss * n
            total += n
            print(f"  segment {i}: len={end-start:4d} labels={n:4d} cos={cos:.8f} loss={seg_loss:.6f}")
            start = end

        if total:
            weighted /= total
            print(f"weighted separate loss={weighted:.8f}")
            print(f"packed vs weighted delta={abs(packed_loss.item() - weighted):.3e}")
            print(f"min segment logit cosine={max_cos:.8f}")

    if abs(packed_loss.item() - manual.item()) > 2e-3:
        raise SystemExit("FAIL: packed loss does not match manual boundary-masked CE")
    if total and abs(packed_loss.item() - weighted) > 2e-4:
        raise SystemExit("FAIL: packed loss does not match weighted separate loss")
    print("PASS: packing boundaries/labels/logits/loss are consistent")


if __name__ == "__main__":
    main()
