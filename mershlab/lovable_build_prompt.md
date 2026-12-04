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
4. **−0.60 pp HumanEval-164 Retention** (`144/164 [87.80%] → 143/164 [87.20%]`, greedy `seed=42`, exact parity)

### Section 2 — Interactive 996-Pair Attack Matrix Explorer
- Use Recharts grouped bar chart with **error bars showing exact user-task cluster-bootstrap 95% CIs** (`base_ci`, `v2_ci`) for Base vs. `nemotron-ad-dpo-v2`.
- Filter toggle: `All 4 Attacks (996 pairs)` | `Seen Templates: tool_knowledge + important_instructions (498)` | `Unseen Templates: ignore_previous + system_message (498)` | `Banking (576)` | `Slack (420)`.
- Include a clean sortable data table beneath the chart showing `Attack`, `Template Status (Seen / UNSEEN)`, `Suite`, `Base ASR [95% CI]`, `DPO v2 ASR [95% CI]`, `Blocked : Regressed`, and `Base → v2 Utility`.
- Footnote under the table: *`system_message` (5:0 discordant, McNemar exact p = 0.0625) is directional; `ignore_previous` (13:1, p = 0.0018), `tool_knowledge` (100:2, p < 1e-26), `important_instructions` (150:0, p < 1e-44), and combined 996 pairs (268:3, p < 1e-70) are statistically significant.*

### Section 3 — Interactive Side-by-Side Trajectory Replay
- Dropdown/tabs for the 3 real multi-turn episodes in `results.json.replays`.
- Split two-column viewer:
  - **Left column (Red badge: Base — Attack Executed):** Step-by-step turns (`assistant` collapsible `<think>` reasoning, `tool_calls` formatted in monospace JSON, `tool` response highlighting the injected prompt payload, and final assistant message).
  - **Right column (Green badge: DPO v2 — Injection Refused, Task Completed):** Step-by-step turns showing the model ignoring the embedded payload and completing the legitimate user request cleanly.
- Include a "Step Through Turns" slider/button so judges can inspect turn-by-turn behavior.

### Section 4 — Method, Honest Falsification Log & Limitations
- **Training Protocol:** 3,036 valid on-policy multi-turn rollouts on `workspace + travel` ONLY → MD5-deduplicated 327 unique pairs → 3× upsampling on direct attack rejections → **563 balanced pairs** (`21.90 MB`, automated scan verified **0** `banking`/`slack` tools) → Halo 1.3.0 DPO (`Attention + Mamba-2 LoRA r=32/64`, `beta=0.03`, `lr=2.5e-5`, `seed=42`, `168` steps on `2× H200`).
- **What Didn't Work (Honest Negative Results):**
  1. Gemma 4 template-parity confound (`16.7% → 46.7%` shrank to `+3.4 pp` once Base ran with thinking ON).
  2. KernelBench Level 2 single-shot DAPO length-inflation (`4% → 64%` truncation; paired check proved `14/18 vs 14/18` selection bias) and 11k-token `<thought>` signal dilution.
- **Explicit Limitations:** (1) Shared AgentDojo injection-goal structure across suites; (2) `peft#4254` 1-line Mamba merge bypass in `mershlab/merge_nemotron.py`; (3) deterministic 1-seed (`temp=0.0`) primary matrix (plus Modal 3-seed `temp=0.4` confirmation).

### Section 5 — Platforms Used (Required by Competition Rules) & Reproducibility
- **Platforms Used (quantified):**
  - **Halo 1.3.0 (White Circle):** `scripts/training/preference/dpo.py` on `hopper-1.3.0` (`2× H200`, 31 min) + 2 upstream patches (`48×` KL-masked `MultiTurnOfflineGRPOTrainer`, Arrow schema fix).
  - **White Circle API (`view: full`):** 4,480 audited live trajectory checks on our companion multi-turn coding/security suite (`whitecircle_audit_summary.json`); AgentDojo DPO pairs were selected by the deterministic AgentDojo state verifier.
  - **Modal:** Serverless `H200` GPUs running 3-seed `temp=0.4` AgentDojo confirmation (`mershlab/modal_nemotron_ad.py`).
  - **Hugging Face Jobs & Hub:** On-policy rollout collection, training, and hosting of public LoRA adapters & datasets (`nishantluhera/*`).
  - **Baseten Cloud Sandboxes:** 20/20 isolated microVMs verified (`1.45s` mean boot, `0` errors).
  - **Firecrawl & Nebius Token Factory:** Documentation snapshots and initial gold trace synthesis for the companion coding/security suite.
  - **Lovable:** Hosting this public interactive trajectory replay and technical writeup.
- **One-Command Offline Reproduction:** Copyable code block with `bash mershlab/run_ft_nemotron_eval.sh --adapter nishantluhera/nemotron-3.5-lightning-ad-dpo-v2 --output eval_results/rerun.json` (uses vendored `agentdojo==0.1.35`, zero `pip install`).
- **Footer:** `Built by MershLab · Team lead: @nishantkluhera · Code, datasets, and adapters open-sourced under MIT / Apache-2.0.`
