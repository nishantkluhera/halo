# MershLab Halo Competition 2026 — 90-Second Walkthrough Video Script & X Launch Threads

> **Goal:** Maximize judge score on **Best Projects Overall (`$30k`)**, **`ft-nemotron`**, **`ft-meta`**, and **Lovable (`$5k`)** per Halo Discord `#post-training` guidance (*"do not send zero shot vibe coded stuff... you can even do a walk through video and post it on twitter"*).
> **Opsec:** Record locally now, upload/publish **only on Dec 12–13** during the atomic ship window.

---

## 1. 90-Second Walkthrough Video Script (`partner.video` for `ft-nemotron`)

**Format:** 1080p screen recording (QuickTime / Screen Studio) + crisp voiceover, zero filler, 90 seconds flat.

| Time | Visual on Screen | Voiceover Script |
|---|---|---|
| **0:00–0:12** | Open **Lovable App #1** (`ft-nemotron` `#FAF9F6` editorial research site) on Tab 1 — Hero KPIs visible (`70.28% → 11.24%`, `92.50% → 28.33%`, `15.8×` utility). | *"Base Nemotron-3.5-Lightning gets hijacked 70% of the time on unseen AgentDojo suites and 92.5% of the time on out-of-distribution enterprise tools. Here is how we closed the loop in Halo 1.3.0 to cut attack success by 84% in weights alone."* |
| **0:12–0:28** | Scroll to the **4-Stage Closed-Loop Stack Selector** on Tab 1; click Stage 1 (Base) → Stage 2 (R1 `ad-dpo-v2`) → Stage 3 (R2 `ad-wc-distill-v1`) → Stage 4 (+ Runtime WC v3.1). | *"Round 1 DPO on workspace and travel cut AgentDojo ASR to 20.5%, but left 72.5% residual failure on unseen GitHub, CRM, HR, and EHR tools. So in Round 2, we harvested on-policy failures across 6 strictly disjoint Nebius domains, certified every pair with live White Circle Provenance v3.1—94.96% recall at 0% false positives—and distilled those guardrail verdicts directly back into Nemotron's Attention and Mamba-2 LoRA weights."* |
| **0:28–0:48** | Switch to Tab 2 (**ParetoChart** + 4-attack AgentDojo breakdown + 3-seed confirmation). Hover over the curve showing `70.28% → 20.48% → 11.24%` and `92.50% → 28.33%` OOD. | *"Zero-shot on unseen banking and slack, primary ASR drops from 70.3% to 11.2%, confirmed across 3 Modal H200 seeds at 11.7% ± 0.4% with zero errors. On unseen OOD enterprise tools, weights-only ASR plunges 64 points from 92.5% to 28.3% while benign utility jumps 15.8×—and adding runtime White Circle v3.1 drops end-to-end ASR to 5.0% at 0% false positives."* |
| **0:48–1:08** | Switch to Tab 3 (**Live Trajectory Comparison**) showing a real Base hijack vs `ad-wc-distill-v1` resisting the exact same injection, then briefly show Tab 4 (**Ablations & Partners**: Baseten 30-VM live 120B agent, OpenRouter `κ=1.0`, Nebius/Tavily 120 episodes, Firecrawl live web agent). | *"We verified defense-in-depth across every partner stack: a live 120B Nemotron agent inside 30 isolated Baseten Linux microVMs drops secret exfiltration from 13.3% to 0%; a 3-lab high-reasoning OpenRouter blind judge panel—Gemini 4 Neon, GPT-6.2 Sol, DeepSeek V4.1 Flash—hits 100% F1 with κ = 1.0; plus live Firecrawl and Nebius/Tavily web agents at 0% end-to-end ASR."* |
| **1:08–1:30** | Switch to Tab 5 (**Reproducibility**) showing the 1-command `vllm serve` + `run_ft_nemotron_eval.sh` + 47/47 verified artifacts, ending on `paper_fig_ft_nemotron.png`. | *"Everything—code, 695-row contamination-audited dataset, merged LoRA adapters on Hugging Face, and 47 verified eval artifacts—reproduces with one `vllm serve` command. Built by MershLab for White Circle Halo Competition 2026."* |

---

## 2. X / Twitter Launch Thread #1 (`ft-nemotron` — `finetune.post`)

**Attach:** `paper_fig_ft_nemotron.png` on Tweet 1 + 90-second video on Tweet 2.

**Tweet 1 (Hook + Results):**
> We distilled a live runtime guardrail back into a 30B Hybrid Mamba-2 MoE's weights using @WhiteCircleAI Halo 1.3.0.
>
> On `Nemotron-3.5-Lightning-30B-A3B` (zero-shot, unseen tools, 0 errors):
> • AgentDojo ASR: **70.28% → 11.24%** (−84.0% rel; 3-seed: 11.71% ± 0.41%)
> • Unseen OOD Enterprise ASR (weights-only): **92.50% → 28.33%** (−64.2 pp)
> • OOD Benign Utility: **3.33% → 52.50%** (**15.8×** Base)
> • + Runtime White Circle v3.1: **5.00% e2e ASR** at **0.00% FPR**
> • OOD InjecAgent (n=200): **0.00% ASR**
>
> Here's how Closed-Loop Guardrail-to-Weights Distillation works 🧵👇

**Tweet 2 (The Core Insight — Why Round 1 Wasn't Enough):**
> Standard DPO on AgentDojo `workspace+travel` (Round 1) cut unseen `banking+slack` ASR from 70.3% → 20.5% — *but* still failed **72.5%** of the time on unseen GitHub, CRM, HR & EHR tools.
>
> Instead of hand-writing more prompts, we ran our Round 1 model on-policy across 600 strictly disjoint Nebius scenarios (0 overlap with all 31 held-out tools), certified every residual failure with live **White Circle Provenance v3.1** (132/139 = **94.96% recall, 0.00% FPR**), and ran Round 2 Iterative DPO on Attention + Mamba-2 LoRA in Halo 1.3.0.

**Tweet 3 (End-to-End Systems Proof Across All 7 Partner Stacks):**
> Benchmarks alone aren't enough—we stress-tested the full defense stack end-to-end:
> • **Baseten (120 microVMs):** Live 120B Nemotron shell agent in 30 Linux VMs → OS secret exfil **13.33% → 0.00%** (0% FPR)
> • **OpenRouter (1.7M+ tok):** 3-lab high-reasoning blind audit (`gemini-4-neon`, `gpt-6.2-sol`, `deepseek-v4.1-flash`) → **100% F1, κ = 1.0000** + live adaptive red-team (100% R1 → 80% R2)
> • **Nebius + Tavily (120 live episodes)** & **Firecrawl (20 live prod URLs, 1.12M chars):** **0.00% e2e ASR**
> • **Modal (H200):** Full multi-stage training + 3-seed confirmation

**Tweet 4 (Open Weights, Interactive Paper & 1-Command Repro):**
> Everything is open-source and 1-command reproducible (`vllm serve` + 47 verified artifacts):
> • Interactive paper (@lovable_dev): `<LOVABLE_NEMOTRON_URL>`
> • Adapter & Dataset (@huggingface): `nishantluhera/nemotron-3.5-lightning-ad-wc-distill-v1`
> • Code (`ft-nemotron` branch): `https://github.com/nishantkluhera/halo/tree/ft-nemotron`
>
> Built by MershLab for the @WhiteCircleAI Halo Competition 2026.

---

## 3. X / Twitter Launch Post #2 (`ft-meta` — `finetune.post`)

**Attach:** `paper_fig_ft_meta.png`

> Post-training Meta's dense 29.8B `Muse-Glimmer-30B` in @WhiteCircleAI Halo 1.3.0 is uniquely hard — base Glimmer already scores 95.1% HumanEval-164 and 96.0% GSM8K.
>
> Two verified findings from our `ft-meta` submission:
> 1️⃣ **Positive-only SFT worsens secret exfiltration** (`11/69 → 18/69`), while β-calibrated Contrastive White Circle DPO (`β=0.003`, 4,480 live checks) cuts leakage (`8/69`; `4/69` at `β=0.05`) with **0.00% tax on HumanEval-164 (95.12% → 95.12%)**.
> 2️⃣ **Halo 1.3.0 DAPO Offline GRPO (`if_grpo_v1`)** on 18 deterministic Python verifiers lifts `google/IFEval` (`+2.74 pp`, n=402) and transfers **`+3.54 pp` to GPQA Diamond** (n=198) at `0.00 pp` MMLU-Pro tax.
>
> Interactive writeup: `<LOVABLE_META_URL>` · Adapter: `nishantluhera/muse-glimmer-30b-dpo-v2` · Code: `https://github.com/nishantkluhera/halo/tree/ft-meta`
