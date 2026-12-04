# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `qwen3-4b-data-processing-cpu16`
- Best-use tracks: `modal`
- Team lead: `@nishantkluhera`
- Branch of the public fork that holds the final code: `opt-hf-data`

## What changed and why

In `halo/data/sources/loading.py`, local `.parquet` files are now read directly into memory via `pyarrow.parquet.read_table`, eliminating the cold `HF_DATASETS_CACHE` Arrow disk rewrite. In `halo/data/preprocessed/tokenization.py` and `halo/data/preprocessed/preparation.py`, raw-text offline preparation with fast HuggingFace tokenizers replaces unbatched 100k-row `datasets.map` calls, the redundant second full-corpus `_drop_rejected_rows` filter pass, and intermediate scratch Arrow disk writes with a single Linux COW-fork 16-GIL Rust-batched `encode_batch_fast` + exact 1,000-row-batch TRL BFD packing pass emitting compact `int32` Arrow lists. The optimization is universal across all model families with fast HF tokenizers and produces bit-identical `batch_digests`.

## Result

- **Headline:** `2,619.9` → **`4,962.3` rows/s** (**`1.894×` / `+89.41%`** speedup) on `qwen3-4b-data-processing-cpu16` (`Qwen/Qwen3-4B-Instruct-2507`, 100,000 FineWeb-Edu rows, CPU only, 16 pinned CPUs, 1 warm-up + 3 interleaved repeats per side, `base_commit` `db5cca3f2f529557a50dc9c76d116469dfbbdb32`).
- **Checks passed on every repeat:** `inputs`, `batch_digests`, `cold_launches`, `whole_launch`.
- **Measured point:** `whole sample`: baseline `2,619.9` rows/s, value `4,962.3` rows/s.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

CPU only (16 pinned CPUs; `run.gpus: 1` per manifest rules for preparation rows), ~2 minutes including sample fetch.

## What it builds on

Nothing (pure PyArrow + HuggingFace `tokenizers` + Halo's existing TRL BFD packer).

## Limits

Applies to `mode: text` offline preparation with fast HF tokenizers (`backend_tokenizer.encode_batch_fast`) and `split_special_tokens=False`; chat-template, VLM, and slow/custom tokenizers stay on the existing `coordinated_map` path. Measured on a 16-vCPU Modal container (`run.hardware` left empty until verified on a listed GPU host).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: `@lukiod`, 2026-12-04
