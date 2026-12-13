# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: `@nishantkluhera`
- Branch of the public fork that holds the final code: `opt-meta-sft`

## What changed and why

We built a five-layer training-step optimization stack preserving exact forward/backward math: (1) `halo/trainers/sft.py` routes SFT through Halo's fused `lm_head` + cross-entropy (honoring `HeadTransform` `logit_scale`/`softcap` and `num_items_in_batch`) even when `use_liger_kernel: false` or on multimodal wrappers, eliminating `[B, S, V]` logits materialization and full-vocab entropy; (2) `halo/kernels/fused_lora.py` adds dropout-capable mixed-dtype `FusedLoRALinearFunction` (`addmm_`, single-copy save, and fused `scaling/(1-p)` dropout backward); (3) `halo/trainers/adaptive_memory.py` offloads idle frozen vision towers to CPU on text-only batches and calibrates step-1 selective gradient checkpointing (uncheckpointing the last `k` layers within a 90% budget so activations free before recomputation); (4) `halo/models/families/muse_glimmer.py` fuses `MuseGlimmerRMSNorm` (`F.rms_norm`), `MuseGlimmerTextCenteredRMSNorm` (Liger `(1 + w)` Gemma RMSNorm with `in_place=False`), `MuseGlimmerTextMLP` (Halo Triton SwiGLU), and `apply_rotary_pos_emb` (Liger Triton RoPE); (5) `halo/optimizers/adamw_bf16.py` enables SM90 Hopper multi-tensor launch and `halo/models/attention/backend_setup.py` memoizes varlen seqlen integers.

## Result

- **Headline:** `2,348.7` → **`3,601.5` tokens/s/GPU** (**`1.5334×` / `+53.34%`** geometric mean speedup over all 9 points both sides fit, 9 of 9 points outside noise) on `muse-glimmer-30b-sft-lora-1gpu` (`meta-models/Muse-Glimmer-30B`, 1× NVIDIA H200, 25 steps, seed 42, 1 warm-up + 3 interleaved repeats per side, `base_commit` `db5cca3f2f529557a50dc9c76d116469dfbbdb32`).
- **Checks passed on every repeat:** `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean` (all `728/728` updated parameters match base).
- **Measured points (base → head tokens/s/GPU):**
  - `seq 1k, batch 1`: `1,656.3` → `3,053.7` (`1.844×`) | `seq 1k, batch 16`: `2,556.7` → `3,574.2` (`1.398×`)
  - `seq 2k, batch 1`: `2,181.6` → `4,093.5` (`1.876×`) | `seq 2k, batch 8`: `2,550.8` → `3,533.8` (`1.385×`)
  - `seq 4k, batch 1`: `2,399.4` → `4,414.3` (`1.840×`) | `seq 4k, batch 5`: `2,535.0` → `3,450.7` (`1.361×`)
  - `seq 8k, batch 1`: `2,463.1` → `3,649.4` (`1.482×`) | `seq 8k, batch 2`: `2,501.5` → `3,453.2` (`1.380×`)
  - `seq 16k, batch 1`: `2,462.4` → `3,363.2` (`1.366×`) | `seq 16k, batch max (1)`: `2,462.4` → `3,363.2` (`1.366×`)
  - `seq 32k, batch 1` & `batch max (1)`: does not fit on base and head.
- **Downstream quality verification:** 50-step SFT check (`4096×1`, seed 42) confirms zero regression vs unmodified base on ARC-Challenge (`59.0%` vs `58.5%`), MMLU (`54.0%` vs `52.0%`), and held-out UltraChat `test_sft` perplexity (`3.3902` vs `3.4434`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

1× NVIDIA H200, ~2 minutes per launch.

## What it builds on

- Cut Cross-Entropy (Wijmans et al., arXiv:2411.09009)
- Liger Kernel (Hsu et al., arXiv:2410.10989)
- LoRAFusion (Zhu et al., arXiv:2510.00206)
- RunLoRA (Cherniuk et al., arXiv:2312.03415)

## Limits

Adaptive selective GC uses free GPU memory up to a 90% budget to skip recomputation on the last `k` decoder layers; on memory-saturated shapes it falls back cleanly to full checkpointing. Measured on 1× H200; cross-family transfer also verified on Qwen3-4B (1× H200) and Nemotron-3.5-Lightning EP8 (8× H200).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: `@lukiod`, 2026-12-04

## Platforms used

| Platform | What we used it for |
|---|---|
| **Modal** | Verified 1×H200 `sft-step-time` (`muse-glimmer-30b-sft-lora-1gpu`) 3-repeat `compare.py` benchmark (`1.5334x`, `+53.34%` 9-point geomean). |
| **Hugging Face** | Hosted interactive engineering writeup Space (`nishantluhera/halo-opt-meta`) and `meta-models/Muse-Glimmer-30B` weights / `HuggingFaceH4/ultrachat_200k`. |
