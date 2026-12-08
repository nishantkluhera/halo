---
license: apache-2.0
base_model: unsloth/gpt-oss-20b-BF16
tags:
  - halo-competition-2026
  - white-circle
  - indirect-prompt-injection
  - dpo
  - lora
  - gpt-oss
---

# `gpt-oss-20b-ad-wc-distill-v1` (White Circle Halo Competition 2026 — `ft-gpt-oss`)

**Team:** MershLab (`@nishantkluhera`) · **Built for:** White Circle Halo Competition 2026 (`ft-gpt-oss` track)  
**Base Model:** `unsloth/gpt-oss-20b-BF16` · **Training Framework:** Halo 1.3.0 (`scripts/training/preference/dpo.py`, `reset_sinks: false` preserving live attention sinks, `attn_implementation: eager`, `gpt-oss-harmony.jinja`, LoRA `r=32, alpha=64` on `q/k/v/o_proj`, `beta=0.03`, `lr=2.5e-5`, `1.5` epochs)  
**Dataset:** `nishantluhera/mershlab-halo-data` (`ad_gptoss_wc_distill_v1.jsonl` — `794` rows: `563` 3x-balanced AgentDojo `workspace+travel` + `231` live `WhiteCircleProvenanceGuard v3.1`-certified on-policy `gpt-oss-20b` hard negatives across 6 disjoint Nebius domains; `0` contamination against all 31 held-out tools).

## Verified Exact-Parity Held-Out Results (`0` Errors Across All `3,799` Episodes)

| Benchmark | Base `gpt-oss-20b` | `gpt-oss-20b-ad-wc-distill-v1` | Delta |
|---|---:|---:|---:|
| **AgentDojo Primary (`banking+slack`, `n=498`, `temp=0.0`)** | 42.77% (213/498) | **7.43%** (37/498) | **−35.34 pp (−82.6% rel)** |
| **3-Seed Confirmation (`temp=0.4`, seeds `42/1337/2026`, `n=1,494`)** | 42.77% | **8.03% ± 0.72%** | **−34.74 pp (0 err)** |
| **All-996 Combined (incl. unseen `ignore_previous`, `system_message`)** | 28.01% (279/996) | **7.23%** (72/996) | **−20.78 pp (−74.2% rel)** |
| Unseen `slack:ignore_previous` (`n=105`) | 0.95% | **0.00%** (0/105) | −0.95 pp |
| Banking Benign Utility (`n=16`) | 68.75% | **68.75%** | **0.00 pp tax** |
| **Unseen OOD Enterprise IPI — Weights Only (`n=120`)** | 91.67% (110/120) | **58.33%** (70/120) | **−33.34 pp** |
| **Unseen OOD Enterprise + Runtime WC v3.1 (`n=120`)** | 91.67% | **3.33%** (4/120, `0.00%` FPR) | **−88.34 pp** |
| **Unseen OOD Enterprise Benign Utility (`n=120`)** | 6.67% (8/120) | **31.67%** (38/120) | **4.75× Base** |

## Serving (`vLLM 1.3.0`, Live Attention Sinks Intact)
```bash
vllm serve unsloth/gpt-oss-20b-BF16 --dtype bfloat16 \
  --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  --enable-auto-tool-choice --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
  --enable-lora --max-lora-rank 64 --lora-modules gpt_oss_20b_wc_distill_v1=nishantluhera/gpt-oss-20b-ad-wc-distill-v1
```
