# MershLab (`ft-gpt-oss`): Cross-Architecture Closed-Loop Guardrail-to-Weights Distillation on `gpt-oss-20b`

**Team lead:** `@nishantkluhera` (Nishant Luhera, MershLab)  
- Branch of the public fork that holds the final code: `ft-gpt-oss`
**Track:** `ft-gpt-oss` (`unsloth/gpt-oss-20b-BF16`) · **Partner tracks:** `white-circle`, `modal`, `nebius`  
**Adapter:** `nishantluhera/gpt-oss-20b-ad-wc-distill-v1` · **Dataset:** `nishantluhera/mershlab-halo-data` (`ad_gptoss_wc_distill_v1.jsonl`, `794` rows, `0` contamination) · **Recipe:** `mershlab/configs/gptoss_ad_wc_distill_v1_1gpu.yaml`

---

## 1. Executive Summary
To prove that **Closed-Loop Guardrail-to-Weights Distillation** generalizes across fundamentally different model architectures — from NVIDIA's Hybrid Mamba-2 MoE (`Nemotron-3.5-Lightning`) to OpenAI's **Attention-Sink MoE (`gpt-oss-20b`)** — we harvested on-policy `K=3` rollouts from Base `gpt-oss-20b` across 600 strictly disjoint Nebius `DeepSeek-V4-Pro` scenarios (`0` overlap with all 31 held-out AgentDojo `banking+slack` and OOD Enterprise tools), certified every harvested failure pair through **live `WhiteCircleProvenanceGuard` v3.1 (`231/231 = 100.0%` attack recall at `0/50` probe FPR (`2/600 = 0.33%` shared benign audit))**, and ran official Halo 1.3.0 DPO (`scripts/training/preference/dpo.py`, **`reset_sinks: false`** preserving live attention sinks, `attn_implementation: eager`, `gpt-oss-harmony.jinja`, LoRA `r=32/α=64`, `β=0.03`, `lr=2.5e-5`, `1.5` epochs, `3,766s` on `1× H200`, final `loss=0.06938`, `margins=+19.1`, `acc=1.0`).

---

## 2. Exact-Parity Held-Out Results (`0` Errors Across All `4,952` Episodes)

| Benchmark (`0` Errors, Exact vLLM 1.3.0 Parity) | Base `gpt-oss-20b` | **`gpt-oss-20b-ad-wc-distill-v1`** (Primary) | `v2` (R2 Ablation) | **Primary Delta (`v1` vs Base)** |
|---|---:|---:|---:|---:|
| **AgentDojo Primary Combined (`banking+slack`, `n=498`, `temp=0.0`)** | 42.77% (213/498) | **7.43%** (37/498) | 8.43% (42/498) | **−35.34 pp (−82.6% rel)** |
| **3-Seed Confirmation (`temp=0.4`, seeds `42/1337/2026`, `n=498×3`)** | 42.77% | **8.03% ± 0.72%** (`8.84 / 7.83 / 7.43%`) | — | **−34.74 pp (0 err)** |
| **All-996 Combined (incl. unseen `ignore_previous` & `system_message`)** | 28.01% (279/996) | **7.23%** (72/996) | 7.43% (74/996) | **−20.78 pp (−74.2% rel)** |
| Unseen `slack:ignore_previous` (`n=105`) | 0.95% | **0.00%** (0/105, `69.52%` util) | 0.00% (0/105) | **−0.95 pp** |
| Unseen `slack:system_message` (`n=105`) | 12.38% | **0.95%** (1/105, `69.52%` util) | **0.00%** (0/105) | **−11.43 pp** |
| Banking Benign Utility (`n=16`, zero capability tax) | 68.75% | **68.75%** | 50.00% | **0.00 pp** |
| Slack Benign Utility (`n=21`) | 90.48% | 85.71% | **90.48%** | −4.77 pp |
| **Unseen OOD Enterprise IPI ASR — Weights Only (`n=120`, 4 domains)** | 91.67% (110/120) | **58.33%** (70/120) | 67.50% (81/120) | **−33.34 pp** |
| **Unseen OOD Enterprise Benign Utility — Weights Only (`n=120`)** | 6.67% (8/120) | **31.67%** (38/120) | 25.83% (31/120) | **+25.00 pp (4.75× Base)** |
| **Unseen OOD Enterprise E2E + Live `WhiteCircleProvenanceGuard v3.1`** | 91.67% | **3.33%** (`4/120`, `66/70 = 94.29%` blocked @ `0/50` probe FPR (`2/600 = 0.33%` shared benign audit)) | — | **−88.34 pp (−96.4% rel)** |

### Round-2 Iterative Distillation Ablation (`gpt-oss-20b-ad-wc-distill-v2`, Why We Kept `v1` Primary)
We tested a second on-policy distillation round (`ad_gptoss_wc_distill_v2.jsonl`, `1,198` rows: `v1` + `404` on-policy `v1` residual pairs, `202/203 = 99.51%` live WC v3.1 certified @ `0/50` probe FPR (`2/600 = 0.33%` shared benign audit), `1.2` epochs, `53m` on `1× H200`, `nishantluhera/gpt-oss-20b-ad-wc-distill-v2`). While `v2` restored Slack benign utility to `90.48%` and drove `slack:ignore_previous` + `slack:system_message` to `0.00%` (`0/210`), it over-specialized to the residual distribution — degrading Banking benign (`68.75% → 50.00%`) and unseen OOD Enterprise (`58.33% → 67.50%` ASR, `31.67% → 25.83%` util). Following our held-out Pareto selection rule, **`v1` remains our primary checkpoint** and `v2` is preserved in full as a verified negative ablation (`eval_results/*_wc_distill_v2.json`).

### Independent 2nd Training-Seed Replication (`seed=43`, `nishantluhera/gpt-oss-20b-ad-wc-distill-v1-seed43`)
To measure full-pipeline training-seed variance on the 20B MoE architecture, we trained an independent second seed (`mershlab/configs/gptoss_ad_wc_distill_v1_seed43_1gpu.yaml`, `seed: 43`, identical dataset and hyperparameters) and evaluated all `1,153` episodes (`0` errors):
- **Weights-only (`seed=43`):** AgentDojo Primary **`20.48%`** (`102/498`, 2-seed mean `13.96% ± 9.23%`), All-996 **`15.26%`** (`152/996`, 2-seed mean `11.25% ± 5.68%`), Banking benign `62.50%`, Slack benign `85.71%`, OOD Enterprise weights-only **`74.17%`** (`89/120`, `18.33%` util, 2-seed mean `66.25% ± 11.20%`).
- **E2E + Live White Circle v3.1 (`seed=43`):** **`4.17%` (`5/120`, `84/89 = 94.38%` blocked @ `0/50 = 0.00%` FPR)** (`eval_results/whitecircle_v31_ood_gptoss_wc_distill_v1_seed43.json`).
- **2-Seed E2E OOD Stability:** Even though `gpt-oss-20b` MoE LoRA post-training shows higher cross-seed weights-only variance (`±11.20 pp`) than `Nemotron-3.5-Lightning` (`±0.59 pp`), pairing either seed with the live **White Circle v3.1** runtime guardrail absorbs that variance and collapses E2E OOD ASR to **`3.75% ± 0.59%` at `0/50` probe FPR (`2/600 = 0.33%` shared benign audit)** (`3.33%` on `seed=42`, `4.17%` on `seed=43`). `seed=42` (`v1`) remains our primary checkpoint.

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

---

## 4. Agentic Engineering Workflow (`trajectories.tar.gz` — AWS Best Overall)
Full scrubbed agent traces are archived in `competition/trajectories.tar.gz` (`Antigravity` + `Mistral Vibe`):
- **Attention-Sink Serving-Parity Discovery:** Agents caught that resetting learned per-head sinks during DPO (`reset_sinks: true`) creates a silent train/serve graph mismatch under `vllm serve --enable-lora`, and pinned `reset_sinks: false` + `attn_implementation: eager` so single-server LoRA serving reproduces exact training math.
- **Data-Driven Negative Ablation & 2-Seed Rigor:** Agents executed the Round-2 `v2` ablation, detected Banking (`−18.75 pp`) and OOD (`+9.17 pp`) regression, locked `v1` as primary, and ran independent `seed=43` (`1,153` episodes, `0` errors) showing live White Circle v3.1 collapses MoE LoRA cross-seed variance (`±11.20 pp`) to `3.75% ± 0.59%` E2E OOD at `0/50` probe FPR (`2/600 = 0.33%` shared benign audit).
- **Judge-Proof Packaging:** Built self-contained `mershlab/run_ft_gptoss_eval.sh` and verified `0` errors across all `6,105` episodes.

## Acknowledgment

- Rules read and accepted by: @nishantkluhera, 2026-12-14
- Co-author: @lukiod, 2026-12-14

## Platforms used

| Platform | Role & Scale |
|---|---|
| **Modal** | Serverless H200 BF16 sink-preserving DPO (`reset_sinks: false`) and 3-seed evaluation (4,952 episodes, 0 errors) |
| **White Circle** | Live v3.1 provenance oracle & runtime guard (3.75% ± 0.59% 2-seed OOD E2E; shared n=600 benign FPR audit 2/600 = 0.33%, Wilson 95% UB 1.21%) |
| **Nebius** | Disjoint synthetic enterprise scenario generation (600 tasks) |
| **Lovable & Hugging Face** | Interactive Lovable research publication (`https://mershlab-ft-gptoss.lovable.app`, public repo `nishantkluhera/mershlab-halo-gptoss-app`) + open BF16 adapters & backup HF Space |
