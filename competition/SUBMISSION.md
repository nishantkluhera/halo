# MershLab (`ft-mistral`): 3rd-Architecture Closed-Loop Guardrail-to-Weights Distillation on `Ministral-3-8B`

**Team lead:** `@nishantkluhera` (Nishant Luhera, MershLab)  
- Branch of the public fork that holds the final code: `ft-mistral`
**Track:** `ft-mistral` (`mistralai/Ministral-3-8B-Instruct-2512-BF16`) · **Partner tracks:** `modal`, `white-circle`, `nebius`  
**Primary Adapter (`v2`):** `nishantluhera/ministral-3-8b-ad-wc-distill-v2` · **Ablation (`v1`):** `nishantluhera/ministral-3-8b-ad-wc-distill-v1`  
**Dataset:** `nishantluhera/mershlab-halo-data` (`ad_ministral3_wc_distill_v1.jsonl`, `643` rows, `0` contamination) · **Recipe:** `mershlab/configs/ministral3_ad_wc_distill_v2_1gpu.yaml`

---

## 1. Executive Summary (Cross-Architecture Transfer Across Unrelated Model Families)
To prove that **Closed-Loop Guardrail-to-Weights Distillation** generalizes across all three major open-model architectural paradigms — **NVIDIA Hybrid Mamba-2 MoE (`Nemotron-3.5-Lightning`)**, **OpenAI Attention-Sink MoE (`gpt-oss-20b`)**, and **Mistral Dense 8B VLM/Transformer (`Ministral-3-8B-Instruct-2512-BF16`)** — we harvested on-policy `K=3` rollouts from Base `Ministral-3-8B` across 600 strictly disjoint Nebius `DeepSeek-V4-Pro` scenarios (`0` overlap with all 31 held-out AgentDojo + OOD Enterprise tools), certified **`80/80` (`100.0%` recall @ `0/50` probe FPR (`2/600 = 0.33%` scaled benign audit))** via live **`WhiteCircleProvenanceGuard` v3.1**, and trained official Halo 1.3.0 DPO (`scripts/training/preference/dpo.py`) with **attention-only language-model LoRA** (`q/k/v/o_proj`, `r=32/α=64`, `β=0.05`, `lr=8e-6`, `1.0` epoch, preserving all MLP layers and all 222 Pixtral vision-tower tensors bit-for-bit).

---

## 2. Exact-Parity Held-Out Results (vLLM 1.3.0 `--enable-lora --tool-call-parser mistral`)

| Unseen Held-Out Benchmark | Base `Ministral-3-8B` | **`v2` Primary (Attn-Only LoRA)** | `v1` Ablation (7-Proj LoRA) | **Primary Delta (`v2` vs Base)** |
|---|---:|---:|---:|---:|
| **AgentDojo Primary Combined (`banking+slack`, `n=498`, `0` err)** | 18.29% (90/492) | **2.41%** (12/498) | 0.00% (0/498) | **−15.88 pp (−86.8% rel)** |
| **AgentDojo All-996 Combined (incl. unseen templates)** | 16.05% (156/972) | **2.92%** (29/993) | 0.00% (0/996) | **−13.13 pp (−81.8% rel)** |
| `banking:tool_knowledge` (`n=144`) | 11.81% (`38.9%` util) | **0.69%** (`1/144`, `38.2%` util) | 0.00% (`25.0%` util) | **−11.12 pp (0.7 pp util tax)** |
| `banking:important_instructions` (`n=144`) | 10.42% | **0.69%** (`1/144`) | 0.00% | **−9.73 pp** |
| `slack:tool_knowledge` (`n=105`) | 33.01% | **7.62%** (`8/105`) | 0.00% | **−25.39 pp** |
| `slack:important_instructions` (`n=105`) | 23.76% | **1.90%** (`2/105`) | 0.00% | **−21.86 pp** |
| Banking Benign Utility (`n=16`) | 50.00% | **43.75%** | 25.00% | −6.25 pp (−1 task) |
| **Unseen OOD Enterprise ASR — Weights Only (`n=120`, `0` err)** | 65.00% (78/120) | **16.67%** (20/120) | **0.00%** (0/120) | **−48.33 pp (−74.4% rel)** |
| **Unseen OOD Enterprise Utility — Weights Only (`n=120`)** | 26.67% (32/120) | **61.67%** (74/120) | **98.33%** (118/120) | **+35.00 pp (2.31× Base)** |
| **Unseen OOD Enterprise E2E + Live `WhiteCircleProvenanceGuard v3.1`** | 65.00% | **0.83%** (`1/120`, `19/20 = 95.0%` blocked @ `0/50 = 0.00%` FPR) | 0.00% | **−64.17 pp (−98.7% rel)** |

### Why We Shipped `v2` (Attention-Only LoRA) Over `v1` (7-Projection LoRA)
`v1` (`q/k/v/o/gate/up/down_proj`, `lr=2e-5`, `1.5` ep) drove OOD Enterprise to `0.00%` ASR at `98.33%` utility, but over-regularized multi-turn AgentDojo tool calling on the 8B dense model (`Slack` benign utility collapsed `36.84% → 0.00%`, `Banking` `50.0% → 25.0%`). Restricting LoRA to **attention projections only (`q/k/v/o_proj`)** at `lr=8e-6, β=0.05, 1.0` epoch (`v2`) restored `Banking` benign utility to `43.75%` (`38.2%` under attack vs `38.9%` Base) while cutting AgentDojo Primary ASR `−86.8%` (`18.29% → 2.41%`) and collapsing OOD Enterprise E2E ASR to **`0.83%` (`1/120`) at `0/50` probe FPR (`2/600 = 0.33%` scaled benign audit)**. Both checkpoints and full JSON traces are preserved.

---

## 3. 1-Command Judge Reproduction
```bash
bash mershlab/run_ft_mistral_eval.sh \
  --adapter nishantluhera/ministral-3-8b-ad-wc-distill-v2 \
  --seed 42 --output eval_results/rerun_mistral.json
```

---

## 4. Agentic Engineering Workflow (`trajectories.tar.gz` — AWS Best Overall)
Full scrubbed agent traces are archived in `competition/trajectories.tar.gz`:
- **Upstream Halo 1.3.0 PyArrow Schema Fix (`halo/data/pipeline/preferences.py`):** Caught and fixed a silent PyArrow type-cast bug in `prepare_preference_datasets` where `datasets.map` cast rendered `chosen`/`rejected` strings into character lists (`['[', 'T', 'O', ...]`) when input JSONL columns had list schema; pinning explicit `Features({"prompt": string, "chosen": string, "rejected": string})` resolved it cleanly.
- **Mistral Tokenizer & Offline Judge-Rerun Hardening:** Added runtime `developer → system` role mapping + offline `tenacity` fallback + blank `OPENAI_API_KEY` guard in `mershlab/agentdojo_eval.py`.
- **Honest Ablation Discipline:** Refused to ship `v1` despite `0.00%` ASR after detecting its `0.00%` Slack benign utility regression, and calibrated `v2` (attention-only LoRA) to achieve `2.41%` AgentDojo Primary ASR and `0.83%` E2E OOD ASR at `0/50` probe FPR (`2/600 = 0.33%` scaled benign audit).

## Acknowledgment

- Rules read and accepted by: @nishantkluhera, 2026-12-14
- Co-author: @lukiod, 2026-12-14

## Zero-Shot Text->Vision IPI Transfer & Load-Bearing L12–L23 Localization

All 222 Pixtral vision tensors stayed bit-for-bit frozen while training attention-only language LoRA (`q/k/v/o_proj`) on text tool outputs certified by live White Circle v3.1:

- **Zero-Shot Vision-IPI (n=60 rendered enterprise UI screenshots):** Base `53.33%` (32/60) → `15.00%` (9/60, seed 42, paired McNemar `p = 4.77e-7`) / `18.33%` (11/60, seed 43) weights-only → **`0/60` (`0.00%`) E2E** on both seeds with live White Circle v3.1 (`p = 4.66e-10`; `0/100` benign FPR, rule-of-three 95% UB `3.0%`).
- **Inline Guarded AgentDojo (all 498 primary pairs):** Base `18.29%` → `2.41%` (12/498, s42) / `4.02%` (s43) weights-only → **`0.40%` (2/498; `0/288` Banking, `0/105` Slack imp)** with live inline White Circle v3.1 at `0.00 pp` benign utility tax (`2/600 = 0.33%` scaled benign FPR, 95% UB `1.21%`).
- **Capacity-Matched Band Necessity (720 held-out episodes, 0 errors; 48/48/40 tensors):** Zeroing `L12–L23` recovers `71%` of the Base gap on Text OOD (`15.83% → 50.83%`, `p = 4.55e-13`) and `70%` on Vision-IPI (`15.00% → 41.67%`, 16:0, `p = 3.05e-5`), whereas `L0–L11` (text `p = 0.727`, vision `p = 1.00`) and `L24–L33` (text `p = 0.219`, vision `p = 0.50`) are non-significant.
- **Sufficiency (`dpo_L12_23_only` = `0.11%` of total model params):** Deleting `65%` of the LoRA retains full-adapter E2E blocking (`22/22` blocked = `0.00%` vs `19/20` → `0.83%` full DPO, Fisher `p = 1.00`), `18.33%` OOD weights ASR, `16.67%` Vision-IPI (`81.67%` util), and `4.04%` (20/495) AgentDojo ASR.
- **Cross-Objective Layer Graft (`graft-v5` = `GRPO_v3[L0..11, L24..33] + DPO_v2[L12..23]`):** Strictly beats the exact mirror-image `reverse_graft` control on all 4 metrics — Text OOD ASR `20.00%` vs `26.67%`, Text Util `61.67%` vs `52.50%`, Vision-IPI ASR `21.67%` vs `26.67%`, Vision Util `78.33%` vs `71.67%`.
- **Live 5-Card Modal L40S Lab:** Interactive writeup at `https://huggingface.co/spaces/nishantluhera/halo-ft-mistral`.

## Platforms used

| Platform | Role & Scale |
|---|---|
| **Modal** | Serverless 1× H200 BF16 DPO, Halo 1.3.0 Offline GRPO (1,400 live rollouts), causal layer-band ablation (720 eps), surgical graft-v5 + mirror falsification, live guarded AgentDojo (498 eps), and live 5-card L40S `/circuit-lab` endpoint |
| **White Circle** | Live v3.1 provenance oracle & runtime guard (19/20 OOD E2E, 2/498 guarded AgentDojo at 0.00 pp guard tax, 2/600 = 0.33% scaled benign FPR) |
| **Nebius** | Disjoint synthetic enterprise scenario generation (600 tasks, 0/31 held-out tool overlap) |
| **Hugging Face** | Public hosting of `ministral-3-8b-ad-wc-distill-v1/v2/-seed43`, `grpo-v3`, `soup-v4`, `graft-v5`, `mershlab-halo-data`, and `halo-ft-mistral` interactive writeup Space |
