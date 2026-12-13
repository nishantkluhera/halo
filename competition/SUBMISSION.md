# Halo Competition Submission — `opt-hf`

- **Track:** `opt-hf` (`sft-step-time` on HuggingFace Transformers / PEFT / TRL)
- **Model:** `Qwen/Qwen3-4B-Instruct-2507`
- **Reference row:** `qwen3-4b-sft-lora-1gpu` (1× NVIDIA H200, 12/12 points)
- **Public fork branch:** `opt-hf-sft` (on `https://github.com/nishantkluhera/halo`)
- **Team lead:** `@nishantkluhera`
- Branch of the public fork that holds the final code: `opt-hf-sft`

## What Changed and Why

Zero model-specific patches — four universal optimizations to Halo's HuggingFace Transformers / PEFT / TRL SFT layer:

1. **Universal fused SFT `lm_head` + cross-entropy (`halo/trainers/sft.py`):** Routes SFT through Halo's `fused_head_loss` (honoring `HeadTransform` `logit_scale`/`softcap` and `num_items_in_batch`) even when `use_liger_kernel` is false, eliminating full `[B, T, V]` logit materialization.
2. **Dropout-capable mixed-dtype `FusedLoRALinearFunction` (`halo/kernels/fused_lora.py`, `halo/model_loading/parallel/peft_setup.py`):** Fuses base + LoRA projections for both `p=0` and `0 < p < 1` (PEFT's default `lora_dropout=0.05`), skipping `x_2d` saves for frozen base weights and folding `scaling/(1-p)` directly into `native_dropout_backward`.
3. **Step-1-calibrated `AdaptiveMemoryController` (`halo/trainers/adaptive_memory.py`):** Measures per-layer recompute footprint on step 1 and safely disables gradient checkpointing on the last `k` decoder layers within a 90% VRAM budget, with a dynamic length guard.
4. **Hopper SM90 AdamW + memoized varlen attention bounds (`halo/optimizers/adamw_bf16.py`, `halo/models/attention/backend_setup.py`).**

## Headline Result

Official 3-repeat interleaved `compare.py run` on **1× NVIDIA H200** (`base_commit` `db5cca3f2f52` vs `head`, 100 steps, seed 42, `HuggingFaceH4/ultrachat_200k`):

- **Geometric mean (12/12 points, 0 slowdowns):** `9,427.6 → 13,153.5 tokens/s/GPU` (**`1.3952×` / `+39.52%`**)
- **All 7 checks passed on every repeat of all 12 points:** `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`.
- **Exact step-1 `grad_norm` match on 12/12 points** and exact `504/504` optimizer parameter updates.

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Peak VRAM (Base/Head) |
|---|---:|---:|---:|---:|
| `seq 1k, batch 1` | `2,686.7` | **`5,460.8`** | **`2.033×`** | `9.3 / 13.9 GiB` |
| `seq 1k, batch 32` | `15,705.3` | **`20,582.2`** | **`1.311×`** | `42.1 / 115.7 GiB` |
| `seq 2k, batch 1` | `5,226.1` | **`10,766.2`** | **`2.060×`** | `10.4 / 19.5 GiB` |
| `seq 2k, batch 32` | `15,353.8` | **`18,221.1`** | **`1.187×`** | `75.8 / 118.5 GiB` |
| `seq 4k, batch 1` | `10,707.4` | **`18,875.4`** | **`1.763×`** | `12.5 / 30.6 GiB` |
| `seq 4k, batch 16` | `14,382.0` | **`16,936.0`** | **`1.178×`** | `75.8 / 118.5 GiB` |
| `seq 8k, batch 1` | `11,714.0` | **`17,935.4`** | **`1.531×`** | `16.7 / 53.0 GiB` |
| `seq 8k, batch 8` | `12,785.0` | **`14,877.9`** | **`1.164×`** | `75.8 / 118.5 GiB` |
| `seq 16k, batch 1` | `10,222.3` | **`14,829.4`** | **`1.451×`** | `25.2 / 97.7 GiB` |
| `seq 16k, batch 4` | `10,505.9` | **`12,003.1`** | **`1.143×`** | `75.8 / 118.5 GiB` |
| `seq 32k, batch 1` | `7,640.5` | **`9,281.6`** | **`1.215×`** | `42.1 / 115.7 GiB` |
| `seq 32k, batch 2` | `7,694.2` | **`8,631.7`** | **`1.122×`** | `75.8 / 118.5 GiB` |

## How to Reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 4096x1
```

Runs on 1× NVIDIA H200 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (~2 min, no tokens or package installs required).

## What Was Reused

- Cut Cross-Entropy (Wijmans et al., arXiv:2411.09009)
- LoRAFusion (Zhu et al., arXiv:2510.00206)
- RunLoRA (Cherniuk et al., arXiv:2312.03415)

## Limitations

- Adaptive selective GC uses unused GPU headroom (up to 90% budget) to skip recomputation on the last `k` decoder layers; on memory-saturated shapes it falls back cleanly to full checkpointing.

## Acknowledgment

- Rules read and accepted by: @nishantkluhera, 2026-12-14
- Co-author: @lukiod, 2026-12-14
- `@lukiod`, 2026-12-04 — confirmed competition acceptance, Terms, README, cutoff, `halo-competition` GitHub App installation, public fork + writeup requirements, and team rules.

## Platforms used

| Platform | What we used it for |
|---|---|
| **Modal** | Verified 1×H200 `sft-step-time` (`qwen3-4b-sft-lora-1gpu`) 3-repeat `compare.py` benchmark (`1.3952x`, `+39.52%` 12-point geomean). |
| **Hugging Face** | Hosted interactive engineering writeup Space (`nishantluhera/halo-opt-hf`), `Qwen/Qwen3-4B`, and `HuggingFaceH4/ultrachat_200k`. |
