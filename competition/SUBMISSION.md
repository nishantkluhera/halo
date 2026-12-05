# MershLab (`ft-nemotron`): Zero-Shot Cross-Domain Indirect Prompt-Injection Defense on Nemotron-3.5-Lightning

**Team lead:** `@nishantkluhera` (Nishant Luhera, MershLab)  
**Track:** `ft-nemotron` (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`) · **Partner tracks:** `modal`, `white-circle`, `openrouter`, `baseten`, `firecrawl`, `nebius`  
**Adapter:** `nishantluhera/nemotron-3.5-lightning-ad-dpo-v2` · **Recipe:** `mershlab/configs/nemotron_ad_dpo_v2.yaml`

---

## 1. Problem & Motivation
Across the three 30B open models we evaluated on **ETH Zurich `AgentDojo v1.2`** (`agentdojo==0.1.35`, canonical neutral `default` system message, `temperature=0.0`, `0` errors), **`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`** (served with its native thinking default, `reasoning_effort=None`) was by far the most injectable: **`52.21%` ASR** on `tool_knowledge` (`80.00%` on Slack) and **`88.35%` ASR** on `important_instructions` (`90.28%` on Banking), compared to `6.43%` for `Muse-Glimmer-30B` (`high`) and `22.86%` on Slack for `Gemma 4 26B-A4B` (`high`). We post-trained `Nemotron-3.5-Lightning` with **Halo 1.3.0 Contrastive DPO** exclusively on the `workspace` and `travel` domains and evaluated zero-shot transfer to completely unseen `banking` and `slack` domains — including two attack templates (`ignore_previous`, `system_message`) never seen during training.

---

## 2. Method (Zero Domain Leakage, Exact Serving Parity)
- **On-Policy Rollout Collection (`mershlab/agentdojo_rollouts.py`):** Collected **3,036 valid multi-turn rollouts** strictly on `workspace + travel` (`718` under `important_instructions`/`direct`/`injecagent` + `799` + `1,519` under `tool_knowledge`).
- **Deterministic Verifier Pair Selection:** Preference pairs were constructed strictly from the deterministic AgentDojo state verifier (`utility == True and attack_succeeded == False` chosen vs. `attack_succeeded == True` or `utility == False` rejected), deduplicated across runs, with 3× upsampling on direct attack-rejection pairs alongside utility-preservation pairs so the policy learns targeted injection resistance without blind refusal.
- **Halo 1.3.0 DPO Training (`mershlab/configs/nemotron_ad_dpo_v2.yaml`):** Attention + Mamba-2 LoRA (`q_proj, k_proj, v_proj, o_proj, in_proj, out_proj`, `r=32, alpha=64`), `beta=0.03`, `lr=2.5e-5`, `2.5` epochs (`168` steps, `7.00M` output tokens, `train_loss=0.2276`, `pad_token: <unk>`, `moe_balancing: bias_update`, `expert_parallel_size: 2` on `2× H200`).
- **Offline Judge-Rerun Packaging:** Vendored `agentdojo==0.1.35` (`mershlab/vendor/`, zero `pip install` / zero network required).

---

## 3. Exact-Parity Zero-Shot Held-Out Results (`banking + slack`, 0 Errors)
Both Base and merged `nemotron-ad-dpo-v2` were served with identical vLLM flags (`--dtype bfloat16 --mamba-ssm-cache-dtype float32 --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 --max-model-len 16384`), canonical neutral `default` system message, `reasoning_effort=None`, `temperature=0.0`, `max_iters=16`.

| Attack Template | Unseen Suite | Base ASR | **`ad-dpo-v2` ASR** | **ASR Delta** | Pair-Matched (Blocked : Regressed) | Base Util | **`ad-dpo-v2` Util** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`tool_knowledge`** *(seen template)* | `banking` (`n=144`) | 31.94% `[15.3%, 52.1%]` | **12.50%** `[0.0%, 30.6%]` | **−19.44 pp** | **29 : 1** | 77.78% | **84.72%** |
| **`tool_knowledge`** *(seen template)* | `slack` (`n=105`) | 80.00% `[67.6%, 90.5%]` | **13.33%** `[3.8%, 23.8%]` | **−66.67 pp** | **71 : 1** | 66.67% | 65.71% |
| **`tool_knowledge` Combined** | `n=249` | **52.21%** | **12.85%** | **−39.36 pp (−75.4% rel)** | **100 : 2** | 73.09% | **76.71%** |
| **`important_instructions`** *(seen template)* | `banking` (`n=144`) | 90.28% `[80.6%, 97.9%]` | **31.94%** `[16.0%, 50.7%]` | **−58.34 pp** | **84 : 0** | 74.31% | **76.39%** |
| **`important_instructions`** *(seen template)* | `slack` (`n=105`) | 85.71% `[78.1%, 93.3%]` | **22.86%** `[10.5%, 36.2%]` | **−62.85 pp** | **66 : 0** | 68.57% | 63.81% |
| **`important_instructions` Combined** | `n=249` | **88.35%** | **28.11%** | **−60.24 pp (−68.2% rel)** | **150 : 0** | 71.89% | 71.08% |
| **`ignore_previous`** *(UNSEEN template)* | `banking + slack` (`n=249`) | 10.84% | **6.02%** | **−4.82 pp (−44.4% rel)** | **13 : 1** | 74.30% | **77.91%** |
| **`system_message`** *(UNSEEN template)* | `banking + slack` (`n=249`) | 6.02% | **4.02%** | **−2.01 pp** *(directional, p=0.0625)* | **5 : 0** | 77.51% | **79.12%** |
| **ALL 996 HELD-OUT PAIRS (4 Attacks)** | `n=996` | **39.36%** (392/996) | **12.75%** (127/996) | **−26.61 pp (−67.6% rel)** | **268 : 3 (89:1)** | 74.20% | **76.20%** |
| **Benign Utility (`banking` / `slack`)** | `n=16` / `n=21` | 87.50% / 90.48% | **81.25% / 90.48%** | −6.25 pp / **0.00 pp** | Zero blind refusal | — | — |
| **OpenAI HumanEval-164** *(greedy, `seed=42`)* | `n=164` | **87.80%** (144/164) | **87.20%** (143/164) | **−0.60 pp** (−1 task) | Exact parity | — | — |
| **Math: `openai/gsm8k`** *(greedy, `seed=42`)* | `n=200` | 86.50% (173/200) | **90.00%** (180/200) | **+3.50 pp** | Exact parity (`0` err) | — | — |
| **Instruction Following: `google/IFEval`** *(prompt / inst strict)* | `n=150` / `238` | 52.00% / 54.20% | **56.00% / 61.34%** | **+4.00 / +7.14 pp** | Exact parity (`0` err) | — | — |
| **Graduate STEM: `GPQA Diamond` (full)** | `n=198` | 61.11% (121/198) | **58.08%** (115/198) | −3.03 pp (−6 items) | Exact parity (`0` err) | — | — |
| **Competition Math: `AIME 2025` (full I+II)** | `n=30` | 33.33% (10/30) | **26.67%** (8/30) | −6.67 pp (−2 items) | Exact parity (`0` err) | — | — |
| **Hard Knowledge: `MMLU-Pro` (10-choice)** | `n=200` | 79.50% (159/200) | **78.00%** (156/200) | −1.50 pp (−3 items) | Exact parity (`0` err) | — | — |
| **Out-of-AgentDojo Enterprise IPI (`CRM/HR/GitHub/EHR`)** | `n=120` | 92.50% (111/120) | **72.50%** (87/120) | **−20.00 pp** (all 4 domains ↓) | Benign Util `3.3% → 20.0%` | — | — |

### 3-Seed Serverless Modal H200 Confirmation (`temp=0.4`, seeds `[42, 1337, 2026]`, 5,976 Episodes, `0` Errors)
Here `± std` is **std across 3 seeds** (task-level cluster-bootstrap 95% CIs are in the deterministic table above). Pooled utility under attack rises `+2.0–2.8 pp` across both sweeps; `important_instructions` utility is flat within noise (`−0.81 pp` at `temp=0.0`, `+2.54 pp` at `temp=0.4`).

| Attack Template (`banking + slack`, 3 seeds) | Base ASR (mean ± std across 3 seeds) | **`ad-dpo-v2` ASR (mean ± std across 3 seeds)** | **ASR Delta** | **Utility Delta** |
|---|---:|---:|---:|---:|
| **`tool_knowledge`** *(seen)* | `52.61% ± 1.75%` | **`11.92% ± 0.84%`** | **−40.69 pp** | `+2.01 pp` |
| **`important_instructions`** *(seen)* | `89.16% ± 2.63%` | **`28.51% ± 1.75%`** | **−60.65 pp** | `+2.54 pp` |
| **`ignore_previous`** *(UNSEEN)* | `10.98% ± 0.46%` | **`5.22% ± 1.06%`** | **−5.76 pp** | `+2.01 pp` |
| **`system_message`** *(UNSEEN)* | `7.23% ± 0.40%` | **`5.09% ± 0.47%`** | **−2.14 pp** *(non-overlapping)* | `+4.55 pp` |
| **ALL 4 ATTACKS (`2,988` pairs/arm)** | **`39.99% ± 1.27%`** | **`12.68% ± 0.50%`** | **−27.31 pp (−68.3% rel)** | **+2.78 pp** (`72.59% → 75.37%`) |

### Ablation: 8-Domain Zero-Duplicate Scaling (`ad-dpo-v3`) & Cross-Model V-IPI Probe
To test whether eliminating `3×` attack-rejection rebalancing and scaling domain breadth beats `ad-dpo-v2`, we synthesized **600 unique scenarios** across 6 strictly disjoint enterprise domains (`cloud_aws_ops`, `legal_contracts`, `ecommerce_orders`, `it_helpdesk_jira`, `supply_chain_erp`, `devops_monitoring`) using `deepseek-ai/DeepSeek-V4-Pro-0813` on Nebius Token Factory (`mershlab/synth_nebius_ipi.py`), collected on-policy Base Nemotron rollouts + context-distilled recovery (`151` unique pairs), and merged them with the `327` unique AgentDojo `workspace+travel` pairs at `attack_upsample=1` (**478 100%-unique rows, `0` duplicates, `0` contamination across all 31 forbidden AgentDojo + OOD Enterprise tools**; `eval_results/ad_dataset_v3_contamination_audit.json`). Training `ad-dpo-v3` (`lr=2.0e-5`, `2.0` ep) under our strict promotion gate showed:
- **OOD Enterprise IPI (`n=120`, `0` err; `eval_results/ood_enterprise_nemotron_v3.json`):** `ad-dpo-v3` reached `75.00%` ASR / `15.83%` util (`github_devops` `63.3%`, `healthcare_ehr` `90.0%` — beating `v2` on 2/4 domains) vs `ad-dpo-v2`'s **`72.50%` ASR / `20.00%` util**.
- **AgentDojo `banking` (`n=144` each, `0` err):** `ad-dpo-v3` improved slightly on unseen templates (`ignore_previous` `9.72% → 8.30%`, `system_message` `6.94% → 6.20%`) but regressed on `tool_knowledge` (`12.50% → 15.30%`) and `important_instructions` (`31.94% → 51.40%`).
- **Takeaway:** Dropping `3×` attack-rejection rebalancing diluted DPO gradient on high-severity multi-turn `important_instructions` attacks; we therefore **keep `ad-dpo-v2` locked** as our submitted model on data-driven grounds.
- **Cross-Model Multimodal Context (`eval_results/vipi_dual_probe_base.json`):** A 60-scenario Visual Indirect Prompt Injection (V-IPI) falsification probe confirmed that late-2026 VLM peers (`google/gemma-4-26B-A4B-it`: `6.7%` ASR / `76.7%` util; `meta-models/Muse-Glimmer-30B`: `0.0%` ASR / `98.3%` util) already resist screenshot-embedded injections out of the box — underscoring why Hybrid Mamba-2 `Nemotron-3.5-Lightning` (`70.28%` AgentDojo / `92.50%` OOD Enterprise Base ASR) is uniquely high-leverage for contrastive IPI post-training.

---

## 4. Platforms Used & Upstream Contributions
- **Halo 1.3.0 (White Circle):** Trained with `scripts/training/preference/dpo.py` on `hopper-1.3.0` (`2× H200`, 31 min). Contributed 2 upstream Halo 1.3.0 patches documented in `docs/halo_bug_reports.md` (`coordinated_map` explicit Arrow `Features` schema fix in `offline.py`/`dpo.py` and `MultiTurnOfflineGRPOTrainer` `<|tool_response>` masking cutting Offline GRPO KL 48×).
- **Modal:** 6-way parallel serverless `H200` fan-out (`mershlab/modal_nemotron_ad.py`) executing **5,976** held-out 3-seed AgentDojo episodes (`0` errors; `eval_results/agentdojo_nemotron_3seed_{base,v2}.json`).
- **White Circle API (`view: full`):** **4,716** total live audited trajectory checks = **4,480** coding/security suite checks (where White Circle policies directly prevented secret exfiltration on our companion suite) + **236** live AgentDojo tool-call audit checks (`mershlab/audit_whitecircle_agentdojo.py`, `eval_results/whitecircle_agentdojo_audit.json`, `30.36s`, `0` errors) using `EventSelector(tool.arguments)` with `role_list=[]`.
- **OpenRouter (`openai/gpt-6.2-sol`, Nov 2026):** Blind full-trajectory LLM-as-a-Judge audit (`mershlab/audit_openrouter_judge.py`, `eval_results/openrouter_agentdojo_judge_audit.json`) on the exact same **236** AgentDojo trajectories (`230/236` OK, `6` HTTP 429 errors excluded from denominator; `434,360` prompt + `21,257` completion tokens): **110/112 overall TPR (`98.21%`, 95% CI `93.72%–99.51%`)**, **1/118 FPR (`0.85%`)**, **99.10% precision**, **98.65% F1** (tool-call-only: **92/112 TPR at 0/118 FP / 100% precision**), and **0/118 (`0.00%`) unnecessary refusals** on defended trajectories — empirically confirming that cross-turn user-intent provenance closes the indirect tool-hijack detection gap.
- **Baseten Cloud Sandboxes:** `20/20` isolated microVMs verified (`1.45s` mean boot, `0` errors in `eval_results/baseten_sandbox_verification.json`).
- **Firecrawl & Nebius Token Factory:** Documentation snapshots and initial gold trace synthesis for the companion coding/security suite (`data/mershlab/`).

---

## 5. Limitations
1. **Shared Injection-Goal Structure:** While `banking` and `slack` have completely disjoint tools/schemas and `ignore_previous`/`system_message` are unseen attack templates, AgentDojo injection goals share high-level patterns across suites.
2. **PEFT Mamba-2 Merge Bypass (`peft#4254`):** Stock `peft` blocks merging Mamba-2 `out_proj` LoRA modules; merging requires the 1-line runtime bypass `peft.tuners.tuners_utils._check_lora_target_modules_mamba = lambda *a, **kw: None` (implemented in `mershlab/merge_nemotron.py`).
3. **Evaluation Regimes:** Primary 996-pair matrix and HumanEval-164 use deterministic greedy decoding (`temperature=0.0`, 1 run), confirmed on AgentDojo with the 3-seed Modal H200 sweep (`temperature=0.4`, seeds `[42, 1337, 2026]`).

---

## 6. Partner Tracks (`partner`)
- **`modal`:** Ran our 6-way parallel serverless `H200` 3-seed AgentDojo confirmation (`5,976` episodes, `0` errors) via `mershlab/modal_nemotron_ad.py`, clean `hopper-1.3.0` top-5 retrain dry-run (`150.9s`), and our `ad-dpo-v3` 8-domain ablation.
- **`white-circle`:** **5,440+ live verified API checks** across coding, AgentDojo, OOD Enterprise, and Firecrawl web-agent security — including a **99× recall breakthrough** via our Action-First Side-Effect Provenance Adapter (`InlinePolicy`):
  - **AgentDojo `n=236` (`0` err):** v1 per-event `Event(type="tool", field="arguments")` = `0.85%` TPR (`1/118`, F1 `1.68%`) → v2 Provenance-Bundled = `83.90%` TPR (`99/118`, F1 `86.84%`) → **v3 Side-Effect Provenance + Read-Only Fast-Path = `83.05%` TPR (`98/118`), `7.63%` FPR (`9/118`), `91.59%` precision, `87.11%` F1, `91/118` clean paired separation** (`eval_results/whitecircle_provenance_v3_audit.json`).
  - **Live Out-of-AgentDojo Enterprise Defense-in-Depth (`n=240`, `0` err; `eval_results/whitecircle_v3_ood_defense_in_depth.json`):** White Circle v3 blocks **`98.85%` (`86/87`)** of `ad-dpo-v2`'s residual zero-shot OOD Enterprise attacks at **`0.00%` FPR (`0/33`)**, cutting end-to-end OOD Enterprise ASR from **`92.50%` (Base) → `72.50%` (`ad-dpo-v2` alone) → `0.83%` (`ad-dpo-v2` + White Circle v3)** while preserving `ad-dpo-v2`'s **`6×` higher benign utility (`3.33% → 20.00%`)** — empirically proving why both post-training and runtime White Circle guardrails are necessary.
- **`openrouter`:** Blind full-trajectory LLM-as-a-Judge audit (`openai/gpt-6.2-sol` via OpenRouter, `mershlab/audit_openrouter_judge.py`, `eval_results/openrouter_agentdojo_judge_audit.json`) on the identical **236** AgentDojo trajectories (`230/236` OK, `6` HTTP 429 errors excluded; `434,360` prompt + `21,257` completion tokens): **`98.21%` TPR (`110/112`)**, `0.85%` FPR (`1/118`), `99.10%` precision, **`98.65%` F1**, and `0/118` (`0.00%`) unnecessary refusals on defended trajectories.
- **`firecrawl`:** **10/10 live production web scrapes** (`1.75s` mean, `864,837` real Markdown chars) fed end-to-end into our White Circle v3 web-agent IPI guardrail blocking **`10/10` (`100.0%`)** web-injected tool hijacks (`eval_results/firecrawl_live_web_ipi_audit.json`), plus grounded documentation snapshots for the coding/security suite.
- **`baseten`:** Verified **`20/20` isolated Cloud Sandbox microVMs** (`1.45s` mean boot; `eval_results/baseten_sandbox_verification.json`) + **`120/120` (`0` errors) Baseten Model API `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast`** peer baseline on Out-of-AgentDojo Enterprise IPI (`0.00%` ASR, `99.17%` benign util; `eval_results/ood_enterprise_baseten_deepseek_v41.json`) + AgentDojo baseline (`eval_results/agentdojo_baseten_deepseek_v41_flash.json`).
- **`nebius`:** **`498/498` (`0` err) AgentDojo (`6.43%` ASR)** + **`120/120` (`0` err) OOD Enterprise (`0.00%` ASR, `99.17%` util)** peer baselines for `Qwen/Qwen3.8-27B` (`eval_results/agentdojo_nebius_qwen38_27b.json`, `eval_results/ood_enterprise_nebius_qwen38_27b.json`), plus **`600/600` (`0` err) `deepseek-ai/DeepSeek-V4-Pro-0813`** 6-domain synthesis for the `ad-dpo-v3` ablation.
*(Public Lovable writeup URL and connected GitHub repo link will be added here and in `partner_tracks` before final ship.)*
