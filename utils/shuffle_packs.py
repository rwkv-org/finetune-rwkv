"""Freeze the training order into the parquet file (deterministic data flow).

RandomSampler at train time makes a bad batch impossible to trace back.  Here
the permutation is baked into the file once, so with
``--train-sampling-strategy sequential`` step N on rank R always reads row
N*num_procs+R, and the same run is reproducible bit for bit.

Two columns are added:
  pack_id  training position, 0..n-1 (what the trainer logs)
  src_row  row index in the un-shuffled parquet (what the data build produced)

  python utils/shuffle_packs.py --src packed/train.parquet --dst packed/train_shuf.parquet --seed 0
"""
from __future__ import annotations

import argparse

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    schema = pq.read_schema(args.src)
    # a 128k x 23k pack file overflows list<int32> offsets; widen to large_list
    wide = pa.schema([
        pa.field(f.name, pa.large_list(pa.int32())) if pa.types.is_list(f.type) else f
        for f in schema
    ])
    table = pq.read_table(args.src).cast(wide)
    # The data pipeline already writes pack_id; replace it with the new
    # training position instead of creating a duplicate column.
    existing = [name for name in ("pack_id", "src_row")
                if name in table.column_names]
    if existing:
        table = table.drop(existing)
    n = table.num_rows

    order = np.random.RandomState(args.seed).permutation(n)
    shuffled = table.take(pa.array(order))
    shuffled = shuffled.append_column("pack_id", pa.array(np.arange(n, dtype=np.int64)))
    shuffled = shuffled.append_column("src_row", pa.array(order.astype(np.int64)))
    pq.write_table(shuffled, args.dst, compression="zstd")

    # sanity: the permutation is a bijection
    assert len(np.unique(order)) == n, "permutation is not a bijection"
    print(f"{n} packs, seed {args.seed} -> {args.dst}")


if __name__ == "__main__":
    main()
