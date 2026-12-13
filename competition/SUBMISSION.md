# Halo Competition Submission — `opt-nemotron`

- **Track:** `opt-nemotron` (`async-rl` / offline GRPO on Nemotron-3.5-Lightning)
- **Model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- **Reference row:** `nemotron-3.5-lightning-offline-grpo-ep8` (8× NVIDIA H100 80GB SXM5, EP8)
- **Public fork branch:** `opt-nemotron-triton` (on `https://github.com/nishantkluhera/halo`)
- **Team lead:** `@nishantkluhera`
- Branch of the public fork that holds the final code: `opt-nemotron-triton`

## What Changed and Why

Nemotron-3.5-Lightning spends 58–65% of training step time in its 23 Mamba-2 layers because Halo's `_grouped_chunk_scan` runs unfused eager fp32 PyTorch einsums that materialize `[B, C, Q, Q, H]` decay/mask tensors (`268 MB`/layer) and O(C²) inter-chunk state contractions (`3.86–7.31 GiB`/layer). We replace it on CUDA with a self-contained, zero-dependency **pure-Triton Mamba-2 SSD chunk scan** (`halo/kernels/mamba2_ssd.py`, dispatched from `halo/models/families/nemotron_h.py`):

1. **Zero-materialization fused Triton SSD forward & backward:** Uses Hopper `tf32x3` tensor-core accumulation (`5.19e-7` forward, `<1e-6` across all 8 gradients vs eager fp32), O(C) sequential state passing, group-shared lower-triangular `CB = C @ B^T`, and zero-atomic group-looped backward kernels (`3.56×–3.69×` Mamba-2 speedup, `2.43×–3.19×` lower scan VRAM).
2. **Heterogeneous EP8 lockstep adaptive selective GC (`halo/trainers/adaptive_memory.py`, `halo/trainers/grpo/offline/trainer.py`, `halo/trainers/sft.py`):** Probes all distinct block types (`mamba` + `moe`), syncs token counts and uncheckpointed layer counts across all 8 EP8 ranks, and uses a reversible length guard to skip recomputation safely within a 78% VRAM budget.
3. **Universal SFT/LoRA & optimizer kernels:** Dropout-capable `FusedLoRALinear`, universal `fused_head_loss`, and Hopper SM90 `adamw_bf16`.

## Headline Result

Official 3-repeat interleaved `compare.py run` on **8× NVIDIA H100 80GB SXM5** (`base_commit` `db5cca3f2f52` vs `head` `81bdd4c6`, 100 steps, seed 42, `openbmb/UltraFeedback` canonical rollout set):

| Point | Base (`db5cca3f`) | Head (`81bdd4c6`) | Official Speedup | Peak VRAM (Base/Head) | Checks (all 3 repeats) |
|---|---:|---:|---:|---:|---|
| `seq 6k, batch 8` | `4.47 samples/s/GPU` | **`6.43 samples/s/GPU`** | **`1.4394×` (+43.94%)** | `44.1 / 53.7 GiB` | `finite_loss`, `batch_digests`, `step1_loss`, `loss_mean` **all OK** |

Step-1 `grad_norm`: `0.5 (0.5 to 0.5) / 0.5`. Parameter updates: `378/378`, matching the first base repeat.

## How to Reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

Runs on unmodified `base_commit` and on this branch inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 8× H100 (~4 min per launch, no tokens or package installs required).

## What Was Reused

- Mamba-2 Structured State Space Duality (Dao & Gu, arXiv:2405.21060)
- Cut Cross-Entropy (Wijmans et al., arXiv:2411.09009)
- LoRAFusion (Zhu et al., arXiv:2510.00206)

## Limitations

- The Triton Mamba-2 SSD kernel dispatches on CUDA for `chunk_size <= 256` (CPU and larger chunk sizes stay on Halo's PyTorch path).
- Adaptive selective GC uses unused VRAM headroom (78% budget for variable-length offline GRPO) and falls back cleanly to full checkpointing on memory-saturated batches.

## Acknowledgment

- Rules read and accepted by: @nishantkluhera, 2026-12-14
- Co-author: @lukiod, 2026-12-14
- `@lukiod`, 2026-12-04 — confirmed competition acceptance, Terms, README, cutoff, `halo-competition` GitHub App installation, public fork + writeup requirements, and team rules.

## Platforms used

| Platform | What we used it for |
|---|---|
| **Modal** | Verified 8×H100 `async-rl` (`nemotron-3.5-lightning-offline-grpo-ep8`) 3-repeat `compare.py` benchmark (`1.4394x`, `+43.94%`) + 1×H200 full-stack `ft-nemotron` DPO speedup check (`-30.6%` step time). |
| **Hugging Face** | Hosted interactive engineering writeup Space (`nishantluhera/halo-opt-nemotron`) and base model weights (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`). |
