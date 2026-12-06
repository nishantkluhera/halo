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

We built a five-layer training-step optimization stack preserving exact forward/backward math: (1) `halo/trainers/sft.py` routes SFT through Halo's fused `lm_head` + cross-entropy (honoring `HeadTransform` `logit_scale`/`softcap` and `num_items_in_batch`) even when `use_liger_kernel: false` or on multimodal wrappers, eliminating `[B, S, V]` logits materialization and full-vocab entropy; (2) `halo/kernels/fused_lora.py` adds mixed-dtype `FusedLoRALinearFunction` (`addmm_` + single-copy `x` save); (3) `halo/trainers/adaptive_memory.py` offloads idle frozen vision towers to CPU on text-only batches and calibrates step-1 selective gradient checkpointing (uncheckpointing the last `k` layers within an 85% budget so activations free before recomputation); (4) `halo/models/families/muse_glimmer.py` fuses `MuseGlimmerRMSNorm` (`F.rms_norm`), `MuseGlimmerTextCenteredRMSNorm` (Liger `(1 + w)` Gemma RMSNorm with `in_place=False`), and `MuseGlimmerTextMLP` (Halo Triton SwiGLU); (5) `halo/optimizers/adamw_bf16.py` enables SM90 Hopper multi-tensor launch and `halo/models/attention/backend_setup.py` memoizes varlen seqlen integers.

## Result

- **Headline:** `2,282.8` → **`3,381.3` tokens/s/GPU** (**`1.4812×` / `+48.12%`** geometric mean speedup over all 9 points both sides fit) on `muse-glimmer-30b-sft-lora-1gpu` (`meta-models/Muse-Glimmer-30B`, 1× NVIDIA H200, 25 steps, seed 42, 1 warm-up + 3 interleaved repeats per side, `base_commit` `db5cca3f2f529557a50dc9c76d116469dfbbdb32`).
- **Long-context unlock:** `seq 32k, batch 1` **OOMs on base**, while our head **fits cleanly at `127.7 GiB`** peak allocated.
- **Checks passed on every repeat:** `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean` (all `728/728` updated parameters match base).
- **Measured points (base → head tokens/s/GPU):**
  - `seq 1k, batch 1`: `1,597.1` → `3,122.8` (`1.955×`) | `seq 1k, batch 16`: `2,517.7` → `3,320.3` (`1.319×`)
  - `seq 2k, batch 1`: `2,076.5` → `3,990.7` (`1.922×`) | `seq 2k, batch 8`: `2,499.6` → `3,286.5` (`1.315×`)
  - `seq 4k, batch 1`: `2,301.5` → `3,925.8` (`1.706×`) | `seq 4k, batch 5`: `2,480.7` → `3,205.5` (`1.292×`, peak `125.3 → 119.0 GiB`)
  - `seq 8k, batch 1`: `2,402.3` → `3,365.2` (`1.401×`) | `seq 8k, batch 2`: `2,440.7` → `3,205.9` (`1.314×`)
  - `seq 16k, batch 1`: `2,409.8` → `3,129.1` (`1.298×`) | `seq 16k, batch max (1)`: `2,409.8` → `3,129.1` (`1.298×`)
  - `seq 32k, batch 1` & `batch max (1)`: base OOM → head fits at `127.7 GiB`.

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

Adaptive selective GC uses free GPU memory up to an 85% budget to skip recomputation on the last `k` decoder layers; on memory-saturated shapes it falls back cleanly to full checkpointing (and lowers peak memory via fused `lm_head` + CE and frozen vision offload, unlocking `seq 32k` on H200). Measured on 1× H200; multi-GPU layouts were not re-measured in this run.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: `@lukiod`, 2026-12-04
