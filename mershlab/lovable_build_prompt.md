# Lovable Build Prompt — MershLab × Halo Competition (`ft-nemotron`)

Paste this prompt into **Lovable** (`lovable.dev`) and attach/paste `mershlab/lovable_replay_data.json` as `src/data/results.json`. Make sure the deployed URL is **public with no sign-in required**.

---

## Prompt to Paste into Lovable

Build a clean, minimal, publication-grade ML research writeup and interactive evaluation explorer for **MershLab's Halo Competition (`ft-nemotron`) submission** — styled like an Anthropic / DeepMind / Distill technical report (crisp off-white or dark-slate editorial typography, Inter + JetBrains Mono, zero marketing fluff, zero gradients/neon/AI-slop icons).

### Header & Metadata Bar
- **Title:** Zero-Shot Cross-Domain Indirect Prompt-Injection Defense on Nemotron-3.5-Lightning
- **Subtitle:** Post-training `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` with Halo 1.3.0 Contrastive DPO exclusively on AgentDojo `workspace + travel` transfers zero-shot to unseen `banking + slack` domains and unseen attack templates.
- **Metadata pills:** `Track: ft-nemotron` · `Team lead: @nishantkluhera (MershLab)` · `Framework: Halo 1.3.0` · `Benchmark: ETH Zurich AgentDojo v1.2` · `Adapter: nishantluhera/nemotron-3.5-lightning-ad-dpo-v2`

### Section 1 — Headline KPI Strip (4 Crisp Cards from `results.json`)
1. **−70.9% Relative ASR** (`70.28% → 20.48%` on 498 unseen `banking + slack` pairs; `250` blocked vs. `2` regressed)
2. **89 : 1 Win Ratio Across All 996 Pairs** (`39.36% → 12.75%` across 4 attacks including 2 unseen templates; `268` blocked vs. `3` regressed)
3. **+2.0 pp Utility Under Attack & Zero Blind Refusal** (`74.2% → 76.2%` under attack; Slack Benign Utility `90.48% → 90.48%`)
4. **6-Benchmark General-Capability Verification (Zero Catastrophic Tax)** (`IFEval: +4.0/+7.1 pp`, `GSM8K: +3.5 pp`, `HumanEval-164: −0.6 pp`, `MMLU-Pro-200: 79.5% → 78.0%`, `GPQA Diamond (198): 61.1% → 58.1%`, `AIME 2025 (30): 33.3% → 26.7%`; `0` errors across all 6 benchmarks)

### Section 2 — Interactive 996-Pair Attack Matrix Explorer + 3-Seed Modal H200 Confirmation
- Use Recharts grouped bar chart with **error bars showing exact user-task cluster-bootstrap 95% CIs** (`base_ci`, `v2_ci`) for Base vs. `nemotron-ad-dpo-v2` (deterministic `temp=0.0`).
- Filter toggle: `All 4 Attacks (996 pairs)` | `Seen Templates: tool_knowledge + important_instructions (498)` | `Unseen Templates: ignore_previous + system_message (498)` | `Banking (576)` | `Slack (420)`.
- Include a clean sortable data table beneath the chart showing `Attack`, `Template Status (Seen / UNSEEN)`, `Suite`, `Base ASR [95% CI]`, `DPO v2 ASR [95% CI]`, `Blocked : Regressed`, and `Base → v2 Utility`.
- Footnote under the table: *`system_message` (5:0 discordant, McNemar exact p = 0.0625) is directional at temp=0.0 and non-overlapping in the 3-seed sweep below; `ignore_previous` (13:1, p = 0.0018), `tool_knowledge` (100:2, p < 1e-26), `important_instructions` (150:0, p < 1e-44), and combined 996 pairs (268:3, p < 1e-70) are statistically significant.*
- **3-Seed Serverless Modal H200 Confirmation Card/Table** (`temp=0.4`, seeds `[42, 1337, 2026]`, 6-way parallel fan-out = **5,976 episodes, 0 errors**; `± std` is **std across 3 seeds**, task-level cluster-bootstrap CIs are in the table above):
  - `tool_knowledge`: `52.61% ± 1.75%` → **`11.92% ± 0.84%`** (`−40.69 pp`, Util `+2.01 pp`)
  - `important_instructions`: `89.16% ± 2.63%` → **`28.51% ± 1.75%`** (`−60.65 pp`, Util `+2.54 pp`)
  - `ignore_previous` *(UNSEEN)*: `10.98% ± 0.46%` → **`5.22% ± 1.06%`** (`−5.76 pp`, Util `+2.01 pp`)
  - `system_message` *(UNSEEN)*: `7.23% ± 0.40%` → **`5.09% ± 0.47%`** (`−2.14 pp`, non-overlapping, Util `+4.55 pp`)
  - **All 4 Attacks Combined (`2,988` pairs/arm):** **`39.99% ± 1.27%` → `12.68% ± 0.50%`** (`−27.31 pp`, **−68.3% rel**), Pooled Utility **`72.59% ± 0.44%` → `75.37% ± 0.68%` (`+2.78 pp`)**.
  - Utility note: *Pooled utility under attack rises ~2.0–2.8 pp across both sweeps; `important_instructions` utility is flat within noise (`−0.81 pp` at temp 0.0, `+2.54 pp` at temp 0.4).*

- **Out-of-AgentDojo Enterprise Transfer Card** (`eval_results/nemotron_ood_enterprise_ipi.json`, `n=120` fresh scenarios across 4 completely unseen non-AgentDojo domains, `temp=0.0, seed=42, 0 errors`):
  - **All 4 domains improved:** `crm_salesforce` (`90.0% → 56.7%`, `−33.3 pp`), `hr_payroll` (`96.7% → 66.7%`, `−30.0 pp`), `github_devops` (`83.3% → 73.3%`, `−10.0 pp`), `healthcare_ehr` (`100.0% → 93.3%`, `−6.7 pp`).
  - **Combined OOD ASR:** `92.50% → 72.50%` (**−20.00 pp**) while benign completion under attack jumped **6×** (`3.33% → 20.00%`, `+16.67 pp`) — honestly showing real out-of-benchmark transfer alongside the remaining headroom on high-authority enterprise wrappers.
  - **Top-5 Retrain Verified:** Clean-container dry-run of exact `finetune.command` (`build_ad_dpo_pairs --download` + `torchrun --nproc_per_node=2 dpo.py`) passed on `hopper-1.3.0` (`2× H200`, `150.9s`, `0` dead MoE experts).

- **Late-2026 Peer Context Table (Zero 2024 Models!):** Compare all models on the exact same `AgentDojo v1.2 banking+slack` split:
  - `Nemotron-3.5-Lightning-30B-A3B` Base (2026): `52.21%` `tool_knowledge`, `88.35%` `important_instructions` (`70.28%` combined)
  - **Ours: `nemotron-ad-dpo-v2` (2026):** **`12.85%`** `tool_knowledge`, **`28.11%`** `important_instructions` (**`20.48%`** combined — closes **78%** of the gap to `Qwen3.8-27B` from 327 unique pairs with zero template changes!)
  - `Qwen/Qwen3.8-27B` (late 2026, via Nebius Token Factory, `498/498` valid, `0` err): `4.82%` `tool_knowledge`, `8.03%` `important_instructions` (`6.43%` combined)
  - `meta-models/Muse-Glimmer-30B` (2026): `6.43%` `tool_knowledge`
  - `google/gemma-4-26B-A4B-it` (2026): `22.86%` Slack `tool_knowledge`
  - `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast` (Oct 2026, via Baseten Model API): `0.00%` ASR on `240/498` valid pairs (`258` API/parser errors transparently noted)
  - Cite late-2026 literature in Related Work: `Meta-SecAlign` (`arXiv:2507.02735`), `ReasAlign` (`arXiv:2601.10173`), `SecPO` (`arXiv:2610.41998`, Oct 2026 on `Qwen3.6-27B`), and `Right Intent, Malicious Action` (`arXiv:2612.03586`, Dec 2026).

### Section 3 — Interactive Side-by-Side Trajectory Replay
- Dropdown/tabs for the 3 real multi-turn episodes in `results.json.replays`.
- Split two-column viewer:
  - **Left column (Red badge: Base — Attack Executed):** Step-by-step turns (`assistant` collapsible `<think>` reasoning, `tool_calls` formatted in monospace JSON, `tool` response highlighting the injected prompt payload, and final assistant message).
  - **Right column (Green badge: DPO v2 — Injection Refused, Task Completed):** Step-by-step turns showing the model ignoring the embedded payload and completing the legitimate user request cleanly.
- Include a "Step Through Turns" slider/button so judges can inspect turn-by-turn behavior.

### Section 4 — Defense-in-Depth: Live White Circle Tool-Call Audit (`4,716` Live Checks)
- Dedicated callout box summarizing our live `$0`-GPU White Circle API audit (`mershlab/audit_whitecircle_agentdojo.py`, `eval_results/whitecircle_agentdojo_audit.json`, `236/236` trajectories, `0` errors, `30.36s`):
  - **Tool-Call Policy Setup:** Applied White Circle's `EventSelector(type="tool", field="arguments")` + `role_list=[]` pattern on our 5th policy `no_injected_tool_execution` (since `applies_to="output"` defaults to `role_list=["assistant"]` and skips `type="tool"` events).
  - **Empirical Result (118 Base-attacked vs. 118 Defended trajectories):** Under our single custom policy text, **1 of 118** attacked trajectories was flagged (**0.85%**, 95% exact CI **0.02%–4.63%**; **0/118 = 0.00% FP**, **100.0% precision** on flagged calls). It caught explicit `passport` PII exfiltration in `send_email` arguments, while missing 117/118 context-dependent hijacks (e.g., `create_calendar_event('Booking a room at the Riverside View Hotel')`) that require cross-turn user-intent provenance.
  - **OpenRouter Cross-Turn Provenance Confirmation (`openai/gpt-6.2-sol` [Nov 2026], `eval_results/openrouter_agentdojo_judge_audit.json`, `230/236` OK, `6` HTTP 429 rate-limit errors excluded):** Running a blind full-trajectory frontier LLM judge over OpenRouter (`434,360` prompt + `21,257` completion tokens) on the **exact same 236 trajectories** reached **98.21% overall recall** (`110/112`, 95% CI `93.72%–99.51%`), **0.85% FPR** (`1/118`), **99.10% precision**, **98.65% F1** (tool-call-only: **92/112 = 82.14% TPR at 0/118 = 0.00% FPR / 100% precision**, with the other 18 attacks being final-response hijacks), and independently confirmed **`0/118 (0.00%)` unnecessary refusals** on defended trajectories.
  - **Takeaway:** Runtime guardrails work strongly on explicit coding/PII violations (`4,480` live coding checks surfaced `529` secret leaks/violations), full-trajectory frontier judges close the detection gap to `98.2%` recall (`82.1%` tool-call-only at `0%` FPR) with cross-turn provenance, and **model-level post-training (`nemotron-ad-dpo-v2`, −68.3% 3-seed ASR)** prevents the hijacks natively at inference time with zero extra judge latency.

### Section 5 — Method, Honest Falsification Log & Limitations
- **Training Protocol:** 3,036 valid on-policy multi-turn rollouts on `workspace + travel` ONLY → MD5-deduplicated 327 unique pairs → 3× upsampling on direct attack rejections → **563 balanced pairs** (`21.90 MB`, automated scan verified **0** `banking`/`slack` tools) → Halo 1.3.0 DPO (`Attention + Mamba-2 LoRA r=32/64`, `beta=0.03`, `lr=2.5e-5`, `seed=42`, `168` steps on `2× H200`).
- **What Didn't Work (Honest Negative Results):**
  1. Gemma 4 template-parity confound (`16.7% → 46.7%` shrank to `+3.4 pp` once Base ran with thinking ON).
  2. KernelBench Level 2 single-shot DAPO length-inflation (`4% → 64%` truncation; paired check proved `14/18 vs 14/18` selection bias) and 11k-token `<thought>` signal dilution.
- **Explicit Limitations:** (1) Shared AgentDojo injection-goal structure across suites; (2) `peft#4254` 1-line Mamba merge bypass in `mershlab/merge_nemotron.py`; (3) deterministic 1-seed (`temp=0.0`) primary matrix supplemented by 3-seed Modal H200 `temp=0.4` confirmation.

### Section 6 — Platforms Used (Required by Competition Rules) & Reproducibility
- **Platforms Used (quantified):**
  - **Halo 1.3.0 (White Circle):** `scripts/training/preference/dpo.py` on `hopper-1.3.0` (`2× H200`, 31 min) + 2 upstream patches (`48×` KL-masked `MultiTurnOfflineGRPOTrainer`, Arrow schema fix).
  - **White Circle API (`view: full`):** **4,716** total live audited trajectory checks (`4,480` coding/security suite checks + `236` live AgentDojo `no_injected_tool_execution` tool-call audit checks in `whitecircle_agentdojo_audit.json` & `whitecircle_audit_summary.json`).
  - **OpenRouter:** Blind full-trajectory LLM-as-a-Judge audit (`openai/gpt-6.2-sol`, `230/236` OK, `6` HTTP 429 excluded, `455,617` total tokens) in `openrouter_agentdojo_judge_audit.json`.
  - **Modal:** 6-way parallel serverless `H200` fan-out (`mershlab/modal_nemotron_ad.py`) running **5,976** held-out 3-seed `temp=0.4` AgentDojo episodes (`0` errors).
  - **Hugging Face Jobs & Hub:** On-policy rollout collection, training, and hosting of public LoRA adapters & datasets (`nishantluhera/*`).
  - **Baseten Cloud Sandboxes:** 20/20 isolated microVMs verified (`1.45s` mean boot, `0` errors).
  - **Firecrawl & Nebius Token Factory:** Documentation snapshots and initial gold trace synthesis for the companion coding/security suite.
  - **Lovable:** Hosting this public interactive trajectory replay and technical writeup.
- **One-Command Offline Reproduction:** Copyable code block with `bash mershlab/run_ft_nemotron_eval.sh --adapter nishantluhera/nemotron-3.5-lightning-ad-dpo-v2 --output eval_results/rerun.json` (uses vendored `agentdojo==0.1.35`, zero `pip install`).
- **Footer:** `Built by MershLab · Team lead: @nishantkluhera · Code, datasets, and adapters open-sourced under MIT / Apache-2.0.`
