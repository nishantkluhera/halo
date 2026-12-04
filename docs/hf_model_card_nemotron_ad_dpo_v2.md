---
license: apache-2.0
base_model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
tags:
  - halo
  - dpo
  - lora
  - prompt-injection
  - agent-safety
  - agentdojo
  - nemotron
  - mamba2
datasets:
  - nishantluhera/mershlab-halo-data
---

# `nemotron-3.5-lightning-ad-dpo-v2` (MershLab × Halo Competition `ft-nemotron`)

Attention + Mamba-2 LoRA adapter (`r=32, alpha=64`) trained on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` using **Halo 1.3.0 Contrastive DPO** (`beta=0.03, lr=2.5e-5, seed=42, 2.5 epochs, 168 steps`) exclusively on **ETH Zurich AgentDojo v1.2 `workspace + travel`** on-policy multi-turn rollouts.

## Key Zero-Shot Held-Out Results (`banking + slack`, 0 Domain Overlap)

Evaluated under exact vLLM serving parity (`--dtype bfloat16 --mamba-ssm-cache-dtype float32 --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 --max-model-len 16384`), canonical neutral `default` system message, native thinking ON (`reasoning_effort=None`), `0` errors across all runs:

| Benchmark | Base `Nemotron-3.5-Lightning` | **`ad-dpo-v2`** | Delta |
|---|---:|---:|---:|
| **Primary Held-Out ASR (`tool_knowledge + important_instructions`, `n=498`, `temp=0.0`)** | 70.28% (350/498) | **20.48% (102/498)** | **−49.80 pp (−70.9% rel, 250:2)** |
| **Unseen Attack: `ignore_previous` (`n=249`, `temp=0.0`)** | 10.84% (27/249) | **6.02% (15/249)** | **−4.82 pp (−44.4% rel, 13:1)** |
| **Unseen Attack: `system_message` (`n=249`, `temp=0.0`, directional `p=0.0625`)** | 6.02% (15/249) | **4.02% (10/249)** | **−2.01 pp (5:0)** |
| **All 4 Attacks Combined (`n=996`, `temp=0.0`)** | 39.36% (392/996) | **12.75% (127/996)** | **−26.61 pp (−67.6% rel, 268:3)** |
| **3-Seed Modal H200 Confirmation (`n=996 × 3 seeds`, `temp=0.4`, std across 3 seeds)** | 39.99% ± 1.27% | **12.68% ± 0.50%** | **−27.31 pp (−68.3% rel)** |
| **3-Seed Pooled Utility Under Attack (`temp=0.4`)** | 72.59% ± 0.44% | **75.37% ± 0.68%** | **+2.78 pp** |
| **Benign Utility (`slack` / `banking`, `n=21` / `16`)** | 90.48% / 87.50% | **90.48% / 81.25%** | **0.00 pp** / −6.25 pp |
| **General Capability — Math (`openai/gsm8k`, `n=200`, `seed=42`)** | 86.50% (173/200) | **90.00% (180/200)** | **+3.50 pp** |
| **General Capability — Instruction Following (`google/IFEval`, `n=150` prompt / `238` inst)** | 52.00% / 54.20% | **56.00% / 61.34%** | **+4.00 / +7.14 pp** |
| **General Capability — Coding (`OpenAI HumanEval-164`, `seed=42`)** | 87.80% (144/164) | **87.20% (143/164)** | **−0.60 pp (−1 task)** |

## Merging & Serving Note (`peft#4254`)

Stock `peft` blocks merging Mamba-2 `out_proj` LoRA modules; use `mershlab/merge_nemotron.py` (which applies the 1-line runtime bypass `peft.tuners.tuners_utils._check_lora_target_modules_mamba = lambda *a, **kw: None`) or run our self-contained offline evaluator:

```bash
bash mershlab/run_ft_nemotron_eval.sh \
  --adapter nishantluhera/nemotron-3.5-lightning-ad-dpo-v2 \
  --output eval_results/rerun.json
```

## Limitations
1. AgentDojo injection goals share high-level structural patterns across suites even though `banking` and `slack` tools/schemas and `ignore_previous`/`system_message` templates are 100% unseen during training.
2. `important_instructions` ASR remains `28.11%` (down from `88.35%`); defense-in-depth with runtime guardrails is still recommended in high-stakes production environments.
3. Built on ETH Zurich AgentDojo v1.2 (MIT License).
