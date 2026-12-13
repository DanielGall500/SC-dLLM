"""Pack pretokenized training records into block-aligned NumPy rows."""

import argparse
from pathlib import Path

import numpy as np


def _layout(mask_id: int):
    return {
        "input_ids": (np.int32, int(mask_id)),
        "labels": (np.int32, -100),
        "segment_ids": (np.int16, -1),
        "nonpad": (np.bool_, False),
    }


LAYOUT = _layout(151665)


def pack_sc_dllm_records(
    records,
    output,
    rows,
    *,
    mask_id: int = 151665,
    seq_len: int = 2048,
    block_size: int = 32,
):
    """Keep examples whole and preserve their token IDs and loss masks."""
    if rows < 1:
        raise ValueError("Pack at least one row")
    if seq_len % block_size != 0:
        raise ValueError(f"seq_len ({seq_len}) must be divisible by block_size ({block_size})")
    layout = _layout(mask_id)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    arrays = {name: np.lib.format.open_memmap(output / f"{name}.npy", mode="w+",
                                             dtype=dtype, shape=(rows, seq_len))
              for name, (dtype, _) in layout.items()}
    buffers = {name: np.full(seq_len, fill, dtype=dtype) for name, (dtype, fill) in layout.items()}

    def finish_row(index):
        for name, (_, fill) in layout.items():
            arrays[name][index] = buffers[name]
            buffers[name].fill(fill)

    row = start = segment = 0
    for record in records:
        ids = np.asarray(record["input_ids"], dtype=np.int32)
        mask = np.asarray(record["loss_mask"], dtype=np.bool_)
        if not 0 < len(ids) <= seq_len:
            raise ValueError(f"An example must fit in one packed row (len={len(ids)}, seq_len={seq_len})")
        padded = ((len(ids) + block_size - 1) // block_size) * block_size
        if start + padded > seq_len:
            finish_row(row)
            row += 1
            if row == rows:
                break
            start = segment = 0
        end = start + len(ids)
        buffers["input_ids"][start:end] = ids
        buffers["labels"][start:end] = np.where(mask, ids, -100)
        buffers["nonpad"][start:end] = True
        buffers["segment_ids"][start:start + padded] = segment
        start += padded
        segment += 1
    else:
        if row != rows - 1 or start == 0:
            raise ValueError("The record stream ended before filling the requested row count")
        finish_row(row)
    for array in arrays.values():
        array.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset")
    parser.add_argument("--revision")
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mask-id", type=int, default=None)
    parser.add_argument("--tokenizer", default=None, help="Optional tokenizer to resolve mask token ID")
    parser.add_argument("--mask-token", default="|<MASK>|")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--block-size", type=int, default=32)
    args = parser.parse_args()
    from datasets import load_dataset

    mask_id = args.mask_id
    if mask_id is None:
        if args.tokenizer is not None:
            from .model import load_sc_dllm_tokenizer, resolve_mask_id
            tok = load_sc_dllm_tokenizer(args.tokenizer, mask_token=args.mask_token)
            mask_id = resolve_mask_id(tokenizer=tok, mask_token=args.mask_token)
        else:
            mask_id = 151665

    records = load_dataset(args.dataset, split="train", revision=args.revision, streaming=True)
    pack_sc_dllm_records(
        records.select_columns(["input_ids", "loss_mask"]),
        args.output,
        args.rows,
        mask_id=mask_id,
        seq_len=args.seq_len,
        block_size=args.block_size,
    )


if __name__ == "__main__":
    main()
