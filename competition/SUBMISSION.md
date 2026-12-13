# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Small`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `inkling2-small-data-processing-cpu16`
- Best-use tracks: `modal`
- Team lead: `@nishantkluhera`
- Branch of the public fork that holds the final code: `opt-inkling-data`

## What changed and why

In `halo/data/sources/loading.py` and `halo/data/preprocessed/prepare_dataset_tool.py`, local `.parquet` files are read directly into memory via `pyarrow.parquet.read_table` overlapped with tokenizer loading, eliminating the cold `HF_DATASETS_CACHE` Arrow disk rewrite. In `halo/data/preprocessed/tokenization.py` and `halo/data/preprocessed/preparation.py`, raw-text offline preparation with fast HuggingFace tokenizers replaces unbatched 100k-row `datasets.map` calls, the redundant second full-corpus `_drop_rejected_rows` filter pass, and intermediate scratch Arrow disk writes with a single Linux COW-fork 16-GIL Rust-batched `encode_batch_fast` + exact 1,000-row-batch TRL BFD packing pass emitting compact `int32` Arrow lists, using LPT byte-mass scheduling (`imap_unordered(chunksize=1)`), pre-fork `gc.freeze()` + worker `gc.disable()`, and unlinked mmap-backed Arrow IPC part files with zero-copy table assembly. The optimization is universal across all model families with fast HF tokenizers and produces bit-identical `batch_digests`.

## Result

- **Headline:** `2,950.4` → **`6,286.1` rows/s** (**`2.131×` / `+113.06%`** speedup) on `inkling2-small-data-processing-cpu16` (`thinkingmachines/Inkling-2-Small`, 100,000 FineWeb-Edu rows, CPU only, 16 pinned CPUs, 1 warm-up + 3 interleaved repeats per side, `base_commit` `db5cca3f2f529557a50dc9c76d116469dfbbdb32`).
- **Checks passed on every repeat:** `inputs`, `batch_digests`, `cold_launches`, `whole_launch`.
- **Measured point:** `whole sample`: baseline `2,950.4` rows/s, value `6,286.1` rows/s.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

CPU only (16 pinned CPUs; `run.gpus: 1` per manifest rules for preparation rows), ~2 minutes including sample fetch.

## What it builds on

Nothing (pure PyArrow + HuggingFace `tokenizers` + Halo's existing TRL BFD packer).

## Limits

Applies to `mode: text` offline preparation with fast HF tokenizers (`backend_tokenizer.encode_batch_fast`) and `split_special_tokens=False`; chat-template, VLM, and slow/custom tokenizers stay on the existing `coordinated_map` path. Measured on a 16-vCPU Modal container (`run.hardware` left empty until verified on a listed GPU host).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: `@lukiod`, 2026-12-04
- Rules read and accepted by: @nishantkluhera, 2026-12-14

## Platforms used

| Platform | What we used it for |
|---|---|
| **Modal** | Verified 16-pinned-CPU `data-processing` (`inkling2-small-data-processing-cpu16`) 3-repeat cold `compare.py` benchmark (`2.1306x`, `+113.06%`). |
| **Hugging Face** | Hosted interactive engineering writeup Space (`nishantluhera/halo-opt-inkling`) and `HuggingFaceFW/fineweb-edu` pinned sample. |
