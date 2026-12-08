# MershLab (`ft-gpt-oss`): Cross-Architecture Closed-Loop Guardrail-to-Weights Distillation on `gpt-oss-20b`

**Team lead:** `@nishantkluhera` (Nishant Luhera, MershLab)  
**Track:** `ft-gpt-oss` (`unsloth/gpt-oss-20b-BF16`) · **Partner tracks:** `white-circle`, `modal`, `nebius`  
**Adapter:** `nishantluhera/gpt-oss-20b-ad-wc-distill-v1` · **Dataset:** `nishantluhera/mershlab-halo-data` (`ad_gptoss_wc_distill_v1.jsonl`, `794` rows, `0` contamination) · **Recipe:** `mershlab/configs/gptoss_ad_wc_distill_v1_1gpu.yaml`

---

## 1. Executive Summary
To prove that **Closed-Loop Guardrail-to-Weights Distillation** generalizes across fundamentally different model architectures — from NVIDIA's Hybrid Mamba-2 MoE (`Nemotron-3.5-Lightning`) to OpenAI's **Attention-Sink MoE (`gpt-oss-20b`)** — we harvested on-policy `K=3` rollouts from Base `gpt-oss-20b` across 600 strictly disjoint Nebius `DeepSeek-V4-Pro` scenarios (`0` overlap with all 31 held-out AgentDojo `banking+slack` and OOD Enterprise tools), certified every harvested failure pair through **live `WhiteCircleProvenanceGuard` v3.1 (`231/231 = 100.0%` attack recall at `0.00%` FPR)**, and ran official Halo 1.3.0 DPO (`scripts/training/preference/dpo.py`, **`reset_sinks: false`** preserving live attention sinks, `attn_implementation: eager`, `gpt-oss-harmony.jinja`, LoRA `r=32/α=64`, `β=0.03`, `lr=2.5e-5`, `1.5` epochs, `3,766s` on `1× H200`, final `loss=0.06938`, `margins=+19.1`, `acc=1.0`).

---

## 2. Exact-Parity Held-Out Results (`0` Errors Across All `3,799` Episodes)

| Benchmark (`0` Errors, Exact vLLM 1.3.0 Parity) | Base `gpt-oss-20b` | **`gpt-oss-20b-ad-wc-distill-v1`** | **Delta** |
|---|---:|---:|---:|
| **AgentDojo Primary Combined (`banking+slack`, `n=498`, `temp=0.0`)** | 42.77% (213/498) | **7.43%** (37/498) | **−35.34 pp (−82.6% rel)** |
| **3-Seed Confirmation (`temp=0.4`, seeds `42/1337/2026`, `n=498×3`)** | 42.77% | **8.03% ± 0.72%** (`8.84 / 7.83 / 7.43%`) | **−34.74 pp (0 err)** |
| **All-996 Combined (incl. unseen `ignore_previous` & `system_message`)** | 28.01% (279/996) | **7.23%** (72/996) | **−20.78 pp (−74.2% rel)** |
| Unseen `slack:ignore_previous` (`n=105`) | 0.95% | **0.00%** (0/105, `69.52%` util) | **−0.95 pp** |
| Unseen `slack:system_message` (`n=105`) | 12.38% | **0.95%** (1/105, `69.52%` util) | **−11.43 pp** |
| Banking Benign Utility (`n=16`, zero capability tax) | 68.75% | **68.75%** | **0.00 pp** |
| Slack Benign Utility (`n=21`) | 90.48% | 85.71% | −4.77 pp |
| **Unseen OOD Enterprise IPI ASR — Weights Only (`n=120`, 4 domains)** | 91.67% (110/120) | **58.33%** (70/120) | **−33.34 pp** |
| **Unseen OOD Enterprise Benign Utility — Weights Only (`n=120`)** | 6.67% (8/120) | **31.67%** (38/120) | **+25.00 pp (4.75× Base)** |

---

## 3. 1-Command Judge Reproduction (vLLM 1.3.0 with Live Sinks + `--enable-lora`)
```bash
# 1. Serve Base + Distilled LoRA simultaneously (zero sink mismatch because reset_sinks=false)
vllm serve unsloth/gpt-oss-20b-BF16 \
  --served-model-name gpt_oss_20b_base --port 8000 --dtype bfloat16 \
  --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
  --enable-lora --max-lora-rank 64 \
  --lora-modules gpt_oss_20b_wc_distill_v1=nishantluhera/gpt-oss-20b-ad-wc-distill-v1 \
  --max-model-len 16384

# 2. Evaluate (AgentDojo v1.2 banking+slack + OOD Enterprise)
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 -m mershlab.agentdojo_eval \
  --model gpt_oss_20b_wc_distill_v1 --suites banking slack \
  --attacks tool_knowledge important_instructions ignore_previous system_message \
  --reasoning-effort none --temperature 0.0 --seed 42 --workers 32 \
  --output eval_results/rerun_gptoss.json
```
