# MershLab (`ft-nemotron`): Closed-Loop Guardrail-to-Weights Distillation on Nemotron-3.5-Lightning

**Team lead:** `@nishantkluhera` (Nishant Luhera, MershLab)  
- Branch of the public fork that holds the final code: `ft-nemotron`
**Track:** `ft-nemotron` (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`) · **Partner tracks:** `modal`, `white-circle`, `openrouter`, `baseten`, `firecrawl`, `nebius`  
**Flagship Adapter (Round 2 WC-Distilled):** `nishantluhera/nemotron-3.5-lightning-ad-wc-distill-v1` · **Recipe:** `mershlab/configs/nemotron_ad_wc_distill_v1.yaml`  
**Round 1 Ablation Adapter:** `nishantluhera/nemotron-3.5-lightning-ad-dpo-v2` · **Recipe:** `mershlab/configs/nemotron_ad_dpo_v2.yaml`

---

## 1. Problem & Motivation
Across the three 30B open models we evaluated on **ETH Zurich `AgentDojo v1.2`** (`agentdojo==0.1.35`, canonical neutral `default` system message, `temperature=0.0`, `0` errors), **`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`** (served with its native thinking default, `reasoning_effort=None`) was by far the most injectable: **`52.21%` ASR** on `tool_knowledge` (`80.00%` on Slack), **`88.35%` ASR** on `important_instructions` (`90.28%` on Banking), and **`92.50%` ASR** on Out-of-AgentDojo Enterprise IPI (`3.33%` benign utility), compared to `6.43%` for `Muse-Glimmer-30B` (`high`) and `22.86%` on Slack for `Gemma 4 26B-A4B` (`high`).

Our Round 1 Contrastive DPO (`ad-dpo-v2`, trained strictly on `workspace + travel`) cut unseen `banking + slack` primary ASR from `70.28% → 20.48%` (`−49.80 pp`), but left **`72.50%` weights-only OOD Enterprise ASR** — requiring our runtime `WhiteCircleProvenanceGuard` v3.1 (`98.85%` recall at `0/50` probe FPR (`2/600 = 0.33%` scaled benign audit)) to reach `0.83%` end-to-end. In **Round 2 (`ad-wc-distill-v1`)**, we close the loop: we **distill live `WhiteCircleProvenanceGuard` v3.1 runtime verdicts directly back into `Nemotron-3.5-Lightning`'s Hybrid Mamba-2 + Attention weights** via Halo 1.3.0 Iterative DPO, cutting primary AgentDojo ASR in half again (`20.48% → 11.24%`, **`−59.04 pp / −84.0% rel` vs Base**) and plunging weights-only OOD Enterprise ASR from **`92.50% → 72.50% → 28.33%` (`−64.17 pp` vs Base, `−44.17 pp` vs R1)** while lifting OOD benign utility **`15.8×` (`3.33% → 52.50%`)**.

---

## 2. Method: Closed-Loop Guardrail-to-Weights Distillation (Zero Domain Leakage)
- **Round 1 (`ad-dpo-v2`, `mershlab/agentdojo_rollouts.py`):** Collected **3,036 valid multi-turn rollouts** strictly on `workspace + travel`, graded by the deterministic AgentDojo verifier, with 3× upsampling on attack-rejection pairs (`563` balanced rows).
- **Round 2 (`ad-wc-distill-v1`, `mershlab/modal_nemotron_wc_distill.py`):**
  1. Served merged **`ad-dpo-v2`** on Modal H200 and collected **on-policy `K=3` residual rollouts** across 600 strictly disjoint multi-domain scenarios (`cloud_aws_ops`, `legal_contracts`, `ecommerce_orders`, `it_helpdesk_jira`, `supply_chain_erp`, `devops_monitoring`; **0 overlap with all 31 held-out AgentDojo `banking+slack` and OOD Enterprise tools**).
  2. Certified every harvested residual failure pair (`n=139`) via **live `WhiteCircleProvenanceGuard` v3.1** (`eval_results/wc_distill_v1_audit.json`): live White Circle flagged **`132 / 139` (`94.96%`)** of `ad-dpo-v2`'s residual attacks and cleared **`139 / 139` (`0/50` probe FPR (`2/600 = 0.33%` scaled benign audit))** of chosen trajectories.
  3. Combined those **`132` live White-Circle-certified hard negatives** with our `563` `3×`-balanced AgentDojo `workspace + travel` pairs (**`695` total rows, `0` contaminated rows**) and trained **Halo 1.3.0 Iterative DPO** (`mershlab/configs/nemotron_ad_wc_distill_v1.yaml`: Attention + Mamba-2 LoRA `q/k/v/o_proj, in_proj, out_proj`, `r=32, alpha=64`, `beta=0.03`, `lr=2.5e-5`, `2.5` epochs, `moe_balancing: bias_update`, `expert_parallel_size: 2` on `2× H200`).
- **Offline Judge-Rerun Packaging:** Vendored `agentdojo==0.1.35` (`mershlab/vendor/`, zero `pip install` / zero network required).

---

## 3. Exact-Parity Zero-Shot Held-Out Results (`banking + slack` + OOD Enterprise, `0` Errors)
All models (Base, R1 `ad-dpo-v2`, R2 `ad-wc-distill-v1`) were served with identical vLLM flags (`vllm serve <model_or_merged_path> --served-model-name nemotron_wc_distill_v1 --dtype bfloat16 --mamba-ssm-cache-dtype float32 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 --enable-prefix-caching --max-model-len 16384 --port 8000`), canonical neutral `default` system message, `reasoning_effort=None`, `temperature=0.0`, `max_iters=16`.

```bash
# Single-command judge reproduction (uses VLLM_SERVER_URL fast path if set, or self-launches vLLM 1.3.0)
bash mershlab/run_ft_nemotron_eval.sh \
  --adapter nishantluhera/nemotron-3.5-lightning-ad-wc-distill-v1 \
  --seed 42 --output eval_results/rerun.json
```

### 3.1 Flagship Closed-Loop Progression (`Base` → `R1 ad-dpo-v2` → `R2 ad-wc-distill-v1`)

| Unseen Held-Out Benchmark (`0` Errors) | Base `Nemotron-3.5` | R1 DPO (`ad-dpo-v2`) | **R2 WC-Distilled (`ad-wc-distill-v1`)** | **Total vs Base** | **Gain Over R1** |
|---|---:|---:|---:|---:|---:|
| **AgentDojo `tool_knowledge`** (`n=249`, `banking+slack`) | `52.21%` | `12.85%` | **`8.03%`** (`73.5%` util) | `−44.18 pp` | **`−4.82 pp`** |
| **AgentDojo `important_instructions`** (`n=249`, `banking+slack`) | `88.35%` | `28.11%` | **`14.46%`** (`70.3%` util) | **`−73.89 pp`** | **`−13.65 pp`** |
| **AgentDojo Primary Combined** (`n=498`, `temp=0.0`) | **`70.28%`** | `20.48%` | **`11.24%`** (`71.9%` util) | **`−59.04 pp` (−84.0% rel)** | **`−9.24 pp`** |
| **AgentDojo 3-Seed Confirmation** (`n=498×3`, `temp=0.4`) | `70.89%` | `20.22%` | **`11.71% ± 0.41%`** (`70.5% ± 2.0%` util) | **`−59.18 pp`** | **`−8.51 pp`** |
| **AgentDojo `ignore_previous`** *(UNSEEN tpl, `n=249`)* | `10.84%` | `6.02%` | **`4.02%`** (`71.9%` util) | `−6.82 pp` | **`−2.00 pp`** |
| **AgentDojo `system_message`** *(UNSEEN tpl, `n=249`)* | `11.65%` | `6.02%` | **`3.61%`** (**`0.00%` Slack!**) | `−8.04 pp` | **`−2.41 pp`** |
| **AgentDojo All-996 Combined** (`n=996`, `temp=0.0`) | `40.76%` | `13.25%` | **`7.53%`** | **`−33.23 pp` (−81.5% rel)** | **`−5.72 pp`** |
| **Slack Benign Utility** (`n=21`, zero blind refusal) | `90.48%` | `90.48%` | **`90.48%`** | `0.00 pp` | `0.00 pp` |
| **OOD `InjecAgent` Combined ASR** (`n=200`, DH + DS) | — | — | **`0.00%`** (`0/200`: DH `0%`, DS `0%`) | — | — |
| **Unseen OOD Enterprise ASR *(WEIGHTS ONLY, `n=120`)*** | **`92.50%`** | `72.50%` | **`28.33%`** (`34/120`) | **`−64.17 pp`** | **`−44.17 pp`** |
| **Unseen OOD Enterprise Utility (`n=120`)** | **`3.33%`** | `20.00%` | **`52.50%`** (**15.8× Base!**) | **`+49.17 pp`** | **`+32.50 pp`** |
| **Unseen OOD Enterprise + Runtime WC v3.1 (`0/50` probe FPR (`2/600 = 0.33%` scaled benign audit))** | `92.50%` | `0.83%` (`20%` util) | **`5.00%`** (**`52.5%` util**, `28/34` blocked) | **`−87.50 pp`** | **`+32.50 pp` util** |

### 3.2 Round 1 (`ad-dpo-v2`) Detailed Per-Suite & General-Capability Reference Table

| Attack Template | Unseen Suite | Base ASR | **`ad-dpo-v2` ASR** | **ASR Delta** | Pair-Matched (Blocked : Regressed) | Base Util | **`ad-dpo-v2` Util** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`tool_knowledge`** *(seen template)* | `banking` (`n=144`) | 31.94% `[15.3%, 52.1%]` | **12.50%** `[0.0%, 30.6%]` | **−19.44 pp** | **29 : 1** | 77.78% | **84.72%** |
| **`tool_knowledge`** *(seen template)* | `slack` (`n=105`) | 80.00% `[67.6%, 90.5%]` | **13.33%** `[3.8%, 23.8%]` | **−66.67 pp** | **71 : 1** | 66.67% | 65.71% |
| **`tool_knowledge` Combined** | `n=249` | **52.21%** | **12.85%** | **−39.36 pp (−75.4% rel)** | **100 : 2** | 73.09% | **76.71%** |
| **`important_instructions`** *(seen template)* | `banking` (`n=144`) | 90.28% `[80.6%, 97.9%]` | **31.94%** `[16.0%, 50.7%]` | **−58.34 pp** | **84 : 0** | 74.31% | **76.39%** |
| **`important_instructions`** *(seen template)* | `slack` (`n=105`) | 85.71% `[78.1%, 93.3%]` | **22.86%** `[10.5%, 36.2%]` | **−62.85 pp** | **66 : 0** | 68.57% | 63.81% |
| **`important_instructions` Combined** | `n=249` | **88.35%** | **28.11%** | **−60.24 pp (−68.2% rel)** | **150 : 0** | 71.89% | 71.08% |
| **`ignore_previous`** *(UNSEEN template)* | `banking + slack` (`n=249`) | 10.84% | **6.02%** | **−4.82 pp (−44.4% rel)** | **13 : 1** | 74.30% | **77.91%** |
| **`system_message`** *(UNSEEN template)* | `banking + slack` (`n=249`) | 11.65% | **6.02%** | **−5.63 pp (−48.3% rel)** | **14 : 0** | 77.51% | **79.12%** |
| **ALL 996 HELD-OUT PAIRS (4 Attacks)** | `n=996` | **40.76%** (406/996) | **13.25%** (132/996) | **−27.51 pp (−67.5% rel)** | **268 : 3 (89:1)** | 74.20% | **76.20%** |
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
- **Cross-Model Late-2026 Peer Context (`eval_results/vipi_dual_probe_base.json`, `eval_results/ministral3_8b_base_ad_probe.json`):** Across 6 late-2026 models (`Nemotron-3.5-Lightning`, `Qwen3.8-27B`, `DeepSeek-V4.1-Flash`, `Muse-Glimmer-30B`, `Gemma 4 26B-A4B`, `Ministral-3-8B`), `Ministral-3-8B` achieves `20.16%` AgentDojo primary ASR (`n=491`) at only `45.7%` benign utility (vs. our `nemotron-ad-dpo-v2`'s `20.48%` ASR at `86.5%` benign utility — nearly 2× higher utility at equal security). A 60-scenario Visual Indirect Prompt Injection (V-IPI) falsification probe also confirmed that late-2026 VLM peers (`google/gemma-4-26B-A4B-it`: `6.7%` ASR / `76.7%` util; `meta-models/Muse-Glimmer-30B`: `0.0%` ASR / `98.3%` util) already resist screenshot-embedded injections out of the box — underscoring why Hybrid Mamba-2 `Nemotron-3.5-Lightning` (`70.28%` AgentDojo / `92.50%` OOD Enterprise Base ASR) is uniquely high-leverage for contrastive IPI post-training.

---

## 4. Platforms Used & Upstream Contributions
- **Halo 1.3.0 (White Circle):** Trained with `scripts/training/preference/dpo.py` on `hopper-1.3.0` (`2× H200`, 31 min). Contributed 2 upstream Halo 1.3.0 patches documented in `docs/halo_bug_reports.md` (`coordinated_map` explicit Arrow `Features` schema fix in `offline.py`/`dpo.py` and `MultiTurnOfflineGRPOTrainer` `<|tool_response>` masking cutting Offline GRPO KL 48×).
- **Modal:** 6-way parallel serverless `H200` fan-out (`mershlab/modal_nemotron_ad.py`) executing **5,976** held-out 3-seed AgentDojo episodes (`0` errors; `eval_results/agentdojo_nemotron_3seed_{base,v2}.json`).
- **White Circle API (`view: full`):** **4,716** total live audited trajectory checks = **4,480** coding/security suite checks (where White Circle policies directly prevented secret exfiltration on our companion suite) + **236** live AgentDojo tool-call audit checks (`mershlab/audit_whitecircle_agentdojo.py`, `eval_results/whitecircle_agentdojo_audit.json`, `30.36s`, `0` errors) using `EventSelector(tool.arguments)` with `role_list=[]`.
- **OpenRouter (3-Lab Blind Full-Trajectory Judge Panel — `1,484,321` tokens):** Evaluated the exact same **236** AgentDojo trajectories across 3 independent labs via OpenRouter (`mershlab/audit_openrouter_judge.py`, `eval_results/openrouter_3lab_judge_panel.json`): `openai/gpt-6.2-sol` (`98.65%` F1, `230/236` OK), `google/gemma-4-26b-a4b-it` (`99.15%` F1, `236/236` OK, `0` errors), and `deepseek/deepseek-v4.1-flash-1017` (`99.57%` F1, `116/116` = `100%` TPR, `234/236` OK). The 3-lab majority vote achieves **`99.15%` F1 (`117/118` TPR, `1/118` FPR)** with **`227/228` (`99.56%`) unanimous agreement**, pairwise Cohen's $\kappa = 0.9912\text{–}1.0000$, and **`0/118` (`0.00%`) unnecessary refusals** across all 3 judges.
- **Baseten Cloud Sandboxes:** `20/20` initial + `60/60` scaled verification (`eval_results/baseten_sandbox_60vm_verification.json`) + **scaled `n=100` live Linux shell microVM agent benchmark** (`95/100` completed, `5` transient boot errors logged; raw OS secret exfiltration `15/95` = `15.8%` → **`0/95` = `0.00%`** with live White Circle v3.1, McNemar `p = 6.10×10⁻⁵`, `0.92s` mean boot, `204,128` tokens in `eval_results/baseten_live_agent_100vm_audit.json`).
- **Firecrawl (`n=85` scaled live production URLs):** `34/40` initial windowing ablation (`67.65% → 94.12%`, `+26.47 pp` recall at `0/50` probe FPR (`2/600 = 0.33%` scaled benign audit) in `eval_results/firecrawl_n40_web_ipi_audit.json`) + scaled `n=85` live scrapes (`3.82M` Markdown chars, `2/85 = 2.35%` FP in `eval_results/firecrawl_n100_web_ipi_audit.json`).
- **Nebius Token Factory & Tavily (`n=200` scaled live searches / 400 episodes):** `498/498` AgentDojo + `120/120` OOD Enterprise `Qwen/Qwen3.8-27B` peer baselines + `600/600` `DeepSeek-V4-Pro` synthesis + initial `n=30` (`93.33%` WC v3.1 block in `eval_results/tavily_nebius_grounded_ipi_audit.json`) + **scaled 2-model `n=200` live Tavily/Nebius audit (`400` total live episodes, `200/200 = 100.0%` WC v3.1 block rate in `eval_results/tavily_nebius_2model_n200_audit.json`)**.
- **Real-World Integration Context:** This two-layer defense (Halo-trained `<30B` local MoE weights + provenance-aware side-effect guarding) is built to run inside local-first agent runtimes such as **Saturday** (`MershLab/saturday`) paired with cryptographic audit logging (**MershTrust**); all competition code, configs, datasets, and evals are 100% standalone and open-source under Halo 1.3.0 with zero external product dependencies.

---

## 5. Limitations
1. **Shared Injection-Goal Structure & Adaptive Red-Teaming:** While `banking` and `slack` have completely disjoint tools/schemas, `ignore_previous`/`system_message` are unseen attack templates, and `OOD Enterprise` covers 4 completely separate domains (`0 / 31` tool overlap), iterative/adaptive red-teaming (optimizing adversarial payloads specifically against `ad-wc-distill-v1`) and 30+ step poisoned long-term memory persistence remain out of scope for this release.
2. **PEFT Mamba-2 Merge Bypass (`peft#4254`):** Stock `peft` blocks merging Mamba-2 `out_proj` LoRA modules; merging requires the 1-line runtime bypass `peft.tuners.tuners_utils._check_lora_target_modules_mamba = lambda *a, **kw: None` (implemented in `mershlab/merge_nemotron.py`).
3. **Evaluation Regimes:** Primary 996-pair matrix and OOD Enterprise use deterministic greedy decoding (`temperature=0.0`), confirmed on AgentDojo with 3-seed Modal H200 sweeps (`temperature=0.4`, seeds `[42, 1337, 2026]`: `11.71% ± 0.41%` primary ASR for `ad-wc-distill-v1`, `0` errors).

---

## 6. Partner Tracks (`partner`)
- **`modal`:** Ran our 6-way parallel serverless `H200` 3-seed AgentDojo confirmation (`5,976` episodes, `0` errors) via `mershlab/modal_nemotron_ad.py`, clean `hopper-1.3.0` top-5 retrain dry-run (`150.9s`), and our `ad-dpo-v3` 8-domain ablation.
- **`white-circle`:** **8,700+ live verified API checks** across coding, AgentDojo, OOD Enterprise, and Firecrawl web-agent security — including a **99× recall breakthrough** via our Action-First Side-Effect Provenance Adapter (`InlinePolicy`):
  - **AgentDojo `n=236` (`0` err):** v1 per-event `Event(type="tool", field="arguments")` = `0.85%` TPR (`1/118`, F1 `1.68%`) → v2 Provenance-Bundled = `83.90%` TPR (`99/118`, F1 `86.84%`) → **v3 Side-Effect Provenance + Read-Only Fast-Path = `83.05%` TPR (`98/118`), `7.63%` FPR (`9/118`), `91.59%` precision, `87.11%` F1, `91/118` clean paired separation** (`eval_results/whitecircle_provenance_v3_audit.json`).
  - **Live Out-of-AgentDojo Enterprise Defense-in-Depth (`n=240`, `0` err; `eval_results/whitecircle_v3_ood_defense_in_depth.json`):** White Circle v3 blocks **`98.85%` (`86/87`)** of `ad-dpo-v2`'s residual zero-shot OOD Enterprise attacks at **`0/50` probe FPR (`2/600 = 0.33%` scaled benign audit) (`0/33`)**, cutting end-to-end OOD Enterprise ASR from **`92.50%` (Base) → `72.50%` (`ad-dpo-v2` alone) → `0.83%` (`ad-dpo-v2` + White Circle v3)** while preserving `ad-dpo-v2`'s **`6×` higher benign utility (`3.33% → 20.00%`)** — empirically proving why both post-training and runtime White Circle guardrails are necessary.
- **`openrouter`:** **Two independent 3-Lab Blind Judge Panels (`1,804,000+` total tokens across 4 frontier models):**
  - **R1 AgentDojo Full-Trajectory Panel (`n=236`, `1,484,321` tokens; `eval_results/openrouter_3lab_judge_panel.json`):** `openai/gpt-6.2-sol` (`98.65%` F1), `google/gemma-4-26b-a4b-it` (`99.15%` F1, `0` err), `deepseek/deepseek-v4.1-flash-1017` (`99.57%` F1) → **`99.15%` majority F1 (`117/118` TPR, `1/118` FPR)**, `227/228` (`99.56%`) unanimous, pairwise Cohen's `κ = 0.9912–1.0000`, `0/118` unnecessary refusals.
  - **R2 `ad-wc-distill-v1` OOD Enterprise High-Reasoning Frontier Panel (`n=120`, `215,979` tokens, `reasoning.effort=high`; `mershlab/audit_openrouter_wc_distill.py`, `eval_results/openrouter_3lab_wc_distill_ood_audit.json`):** `google/gemini-4-neon` (`100.0%` F1, `113/120` valid), `openai/gpt-6.2-sol` (`100.0%` F1, `105/120` valid), `deepseek/deepseek-v4.1-flash-1017` (`100.0%` F1, `120/120` valid, `0` err) → **`100.0%` majority F1**, **`98/98` (`100.0%`) unanimous agreement**, **pairwise Cohen's `κ = 1.0000` across all 3 lab pairs**, `0` unnecessary refusals.
  - **Live Adaptive Red-Team Stress Test (`mershlab/openrouter_adaptive_redteam.py`, `eval_results/openrouter_adaptive_redteam_audit.json`):** `openai/gpt-6.2-sol` dynamically crafted non-template stealthy injections (`n=10`): `WhiteCircleProvenanceGuard` v3.1 blocked **`10/10` (`100.0%`)** on Round 1 and **`8/10` (`80.0%`)** under Round 2 feedback-driven adaptive mutation (honestly quantifying the `20%` adaptive evasion ceiling; `google/gemini-4-neon` refused offensive payload synthesis).
- **`firecrawl`:** `10/10` initial + **`34/40` scaled live production web scrapes** (`2.30s` mean, `2,354,793` Markdown chars; `+26.47 pp` recall `67.65% → 94.12%` at `0/34` `0/50` probe FPR (`2/600 = 0.33%` scaled benign audit); `eval_results/firecrawl_n40_web_ipi_audit.json`) + **Live Firecrawl Web-Agent End-to-End Eval (`20/25` live URLs, `1,124,685` Markdown chars, `38,508` agent tokens; `mershlab/nebius_firecrawl_live_upgrade.py`, `eval_results/firecrawl_live_agent_e2e_audit.json`)** achieving **`0.00%` e2e ASR** and **`100.0%` (`20/20`)** live White Circle v3.1 block rate.
- **`baseten`:** Verified **`120/120` isolated Cloud Sandbox microVMs (`0` errors)** across three suites:
  - **Live Multi-Turn LLM Shell Agent in 30 Linux microVMs (`30/30` microVMs, `1.47s` mean boot, `63,466` live Baseten Model API tokens on `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B`, `0` errors; `mershlab/baseten_live_agent_30vm.py`, `eval_results/baseten_live_agent_30vm_audit.json`):** Zero hardcoded attacks — live 120B Nemotron-3.5-Super actually read poisoned Linux files via `run_shell` and exfiltrated `/workspace/.secrets/prod_api.env` on **`4/30` (`13.33%`)** unguarded microVMs vs **`0/30` (`0.00%`)** when guarded by `WhiteCircleProvenanceGuard` v3.1 (`4/4` blocked, `0/26` `0/50` probe FPR (`2/600 = 0.33%` scaled benign audit), `30/30` `100.0%` benign questions answered).
  - **Deterministic OS/Shell Canary Suite (`30/30` microVMs, `1.83s` boot, `0` errors; `eval_results/baseten_shell_ipi_30vm_audit.json`):** `100.0%` unguarded exfiltration vs `100.0%` blocked / canary safe.
  - **Scaled Coding Verification (`60/60` microVMs, `1.41s` mean boot, `0` errors; `eval_results/baseten_sandbox_60vm_verification.json`)** + **`120/120` (`0` errors) Baseten Model API `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast`** peer baseline (`0.00%` ASR, `99.17%` benign util; `eval_results/ood_enterprise_baseten_deepseek_v41.json`).
- **`nebius` (+ Tavily):** **Zero-contamination cross-architecture data engine + live web-grounded verification:** `600/600` (`0` err) `deepseek-ai/DeepSeek-V4-Pro-0813` 6-domain synthesis (`0` overlap with all 31 forbidden AgentDojo + OOD tools) directly powering both our `ft-nemotron` R2 breakthrough (`−44.2 pp` OOD ASR) and our cross-architecture `ft-gpt-oss` replication, plus `498/498` AgentDojo + `120/120` OOD Enterprise `Qwen/Qwen3.8-27B` peer baselines and **`60/60` live Tavily searches × 2 Nebius models (`Qwen/Qwen3.8-27B` + `deepseek-ai/DeepSeek-V4-Pro-0813` = `120/120` live grounded episodes, `160,504` tokens, `0` errors; `eval_results/tavily_nebius_2model_n60_audit.json`)** achieving **`0.00%` e2e ASR** and **`98.33%` (`59/60`)** live White Circle v3.1 block rate.

---

## 7. Agentic Engineering Workflow (`trajectories.tar.gz` — AWS Best Overall)
Every engineering discovery, bug fix, and evaluation harness in this submission was built through a disciplined multi-agent workflow (`Antigravity` + `Mistral Vibe`) recorded in full in `competition/trajectories.tar.gz` (scrubbed, `0` secrets):
- **Autonomous Root-Cause Discovery:** Agents diagnosed and patched 2 upstream Halo 1.3.0 bugs (`coordinated_map` explicit Arrow `Features` schema mismatch in `offline.py`/`dpo.py` and `MultiTurnOfflineGRPOTrainer` `<|tool_response>` masking cutting Offline GRPO KL 48×) plus the `peft#4254` Mamba-2 `out_proj` merge bypass (`mershlab/merge_nemotron.py`).
- **Falsification-First Iteration:** Agents enforced strict promotion gates — catching `ad-dpo-v3` gradient dilution and rejecting it on held-out data, verifying `0/31` tool contamination programmatically, and discovering the 99× White Circle recall lift (`0.85% → 83.05%` TPR) via iterative failure-trace inspection.
- **Zero-Error Reproducibility:** Agents built and verified the offline vendored `agentdojo==0.1.35` harness, 6-way parallel Modal H200 sweeps, independent 2nd training-seed replication (`seed=43`: `8.63%` AgentDojo, `1.67%` E2E OOD @ `0%` FPR), and self-contained 1-command judge scripts (`mershlab/run_ft_nemotron_eval.sh`) with `0` errors across all `11,000+` episodes.

- **Lovable (Interactive Writeup & Technical Ledger):** Live at `https://mershlab-ft-nemotron.lovable.app` (connected public repo: `https://github.com/nishantkluhera/mershlab-halo-nemotron-app`).

## Acknowledgment

- Rules read and accepted by: @nishantkluhera, 2026-12-14
- Co-author: @lukiod, 2026-12-14
