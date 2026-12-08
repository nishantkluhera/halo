# Lovable App #1 (`ft-nemotron`) — Point-0-to-Next-Level Scrollytelling Redesign Prompt

> **How to use:** Paste everything inside the fenced prompt block below directly into Lovable App #1 (`08b68cc9-014e-479e-98bb-4064b3f4e4f5`). Keep in **Preview mode** until the Dec 12–13 atomic ship window, then share the preview URL back so we can run a full browser visual QA pass on every chapter and `/details`.

---

```text
Redesign this application from a 5-tab static report into a flagship, zero-login interactive scrollytelling research publication with a companion `/details` technical ledger route for MershLab's `ft-nemotron` submission ("Closed-Loop Guardrail-to-Weights Distillation on Nemotron-3.5-Lightning") in the White Circle Halo Competition 2026.

=====================================================================
1. DESIGN SYSTEM & ORIGINAL VISUAL IDENTITY (ZERO AI SLOP)
=====================================================================
- Aesthetic Philosophy: Swiss editorial science meets Anthropic / Distill.pub / Linear craft — alternating warm archival paper chapters (`#FAF9F6` / `#FFFFFF` with crisp `1px solid #E5E2DC` hairlines) and dramatic deep obsidian chapters (`#0C0D10` / `#111318` with `1px solid rgba(255,255,255,0.09)` borders) so every chapter reads like a distinct print-and-digital magazine spread.
- Typography (load from Google Fonts):
  - Display & Section Headings: `Newsreader` (serif, tight tracking `-0.025em`)
  - Body Prose & UI: `Inter` (clean geometric legibility)
  - Data, Eyebrows, Code, Provenance Popovers, Receipts: `JetBrains Mono` (strictly `font-variant-numeric: tabular-nums`)
- Color System (disciplined semantic restraint — NO neon gradients, NO generic purple SaaS):
  - Ink Primary: `#18181B` · Ink Muted: `#52525B`
  - Primary Signal Accent (Distilled R2 `ad-wc-distill-v1` & gains): Deep Terracotta `#C2410C` (soft tint `#FFF7ED`)
  - Verified Defense / Safe / Pass: Forest Emerald `#15803D` (soft tint `#F0FDF4`)
  - Vulnerability / Hijack / Regression: Crimson `#B91C1C` (soft tint `#FEF2F2`)
  - Runtime Guardrail (White Circle v3.1): Crisp Cobalt `#1D4ED8` (soft tint `#EFF6FF`)
- Signature Original Visual Motif ("The Containment Loop"):
  - An interactive animated SVG concentric containment ring in the Hero visualizing our 4-stage Closed-Loop Distillation cycle (Base `70.3% / 92.5%` → R1 `ad-dpo-v2` `20.5% / 72.5%` → Live White Circle v3.1 Oracle `132/139` → R2 `ad-wc-distill-v1` `11.2% / 28.3% → 5.0% e2e`), with a traveling signal pulse and a `"Replay loop"` button.
- CRITICAL LAYOUT & POLISH RULES (ZERO OVERLAPS):
  - Fixed centered floating glass top pill navbar (`border-radius: 9999px`, `backdrop-filter: blur(16px)`): geometric containment-ring brand mark + `"Closed-Loop Distillation"` + 7 chapter anchor links (`Problem`, `Method`, `Results`, `Honesty`, `Systems`, `Demo`, `Reproduce`) with inverted `#18181B` active pill tracking scroll position + right-aligned solid-black CTA pill `"Details →"` linking to `/details`.
  - Fixed centered bottom progress capsule (`bg-[#18181B]/95 text-white`, subtle terracotta progress underline, `"00 · PREMISE"` → `"08 · PLATFORMS"`, interactive click-to-jump chapter stepper).
  - STRICT CLEARANCE: Every `<section>` MUST have `scroll-mt-28 pt-24 pb-24` (and footer `pb-32`) so the floating top navbar NEVER clips a heading and the bottom progress capsule NEVER overlaps any card or text.
  - Smooth scroll-reveal fade+deblur transitions on chapter headers (`opacity-0 translate-y-3` → settled crisp state).

=====================================================================
2. GLOBAL FEATURE: CLICK/HOVER PROVENANCE LEDGER POPOVERS
=====================================================================
- Create a reusable `<ProvenanceMetric>` component used on EVERY key metric throughout the article (dotted underline + `cursor-pointer`).
- Hovering or clicking any metric opens a crisp dark `#0C0D10` monospace popover showing:
  - `ID`: e.g. `agentdojo.r2.primary_asr`
  - `ARTIFACT`: exact file path (e.g. `eval_results/agentdojo_nemotron_wc_distill_v1.json`)
  - `CALCULATION / VERIFICATION`: exact numerator/denominator and condition (e.g. `56 / 498 pairs · temp=0.0 · 0 errors · unseen banking+slack`)
- Every single number below is 100% verified from commit `a2bfa129` (47/47 artifacts on disk). Do NOT invent or alter any number.

=====================================================================
3. CONTINUOUS SCROLLYTELLING CHAPTERS (MAIN ROUTE `/`)
=====================================================================

### HERO (Full-bleed warm archival `#FAF9F6` editorial canvas with subtle architectural grid + interactive Containment Loop SVG)
- Top metadata eyebrow (monospace, clean): `MERSHLAB RESEARCH · TRACK: FT-NEMOTRON · TEAM LEAD: @NISHANTKLUHERA · HALO 1.3.0`
- Left Column:
  - Title (`Newsreader`, 44px–56px): `"Closed-Loop Guardrail-to-Weights Distillation"`
  - Subtitle: `"Distilling live White Circle runtime provenance verdicts back into NVIDIA Nemotron-3.5-Lightning's Attention + Mamba-2 weights — cutting unseen AgentDojo hijacks by 84.0% and OOD Enterprise hijacks by 64.2 pp while lifting benign utility 15.8×."`
  - 4 crisp action pills: `Model (HF) ↗`, `Dataset (HF) ↗`, `Code (ft-nemotron) ↗`, `Jump to Results ↓`
- Right Column:
  - Interactive animated SVG **"Containment Loop"** diagram showing the 4 stages (`01 Base`, `02 R1 DPO`, `03 WC v3.1 Oracle`, `04 R2 Distilled Weights + Runtime`) with clickable stage nodes that highlight live metrics and a `"Replay loop"` button.
- Bottom 4-Column Hero KPI Strip (3 crisp `#FFFFFF` hairline cards + 1 high-contrast `#0C0D10` obsidian card):
  1. `70.28% → 11.24%` — Unseen AgentDojo Primary ASR (`−59.04 pp / −84.0% rel`, `n=498`, `3-seed: 11.71% ± 0.41%`, `0` err)
  2. `92.50% → 28.33%` — Unseen OOD Enterprise ASR, Weights Only (`−64.17 pp` across GitHub/CRM/HR/EHR; `5.00%` e2e + WC v3.1 at `0%` FPR)
  3. `3.33% → 52.50%` — OOD Enterprise Benign Utility (`15.8×` Base, `2.6×` R1; Slack benign utility held at `90.48%`)
  4. *(Obsidian `#0C0D10` high-contrast honesty card)* `20.0%` — **THE RESIDUAL GAP · ADAPTIVE RED-TEAM** (`gpt-6.2-sol` R2 feedback-driven mutation evaded `2/10` runtime checks; why weights + runtime must co-evolve)

### STOP 00 · THE PREMISE (Full-width rounded `#0C0D10` obsidian statement card)
- 2-column editorial thesis:
  - Left (`Newsreader`, large white text): `"Runtime guardrails catch attacks after the model already decided to obey them. Static DPO patches yesterday's templates and collapses on unseen enterprise tools."`
  - Right (`Inter`, cool silver text): `"We close the loop: harvest on-policy residual failures from Round 1 across 6 strictly disjoint enterprise domains, certify every pair through a live White Circle v3.1 provenance guardrail (94.96% recall, 0.00% FPR), and distill those runtime decisions directly into Nemotron-3.5's Attention + Mamba-2 LoRA weights in Halo 1.3.0."`

### STOP 01 · THE PROBLEM — Interactive Defense-in-Depth Simulator (`#FAF9F6` light canvas)
- Asymmetric header (`STOP 01 · THE PROBLEM` + `"Why single-layer defenses break on real tools"` left; concise explanation of indirect prompt injection in untrusted read-tool outputs right).
- **Interactive Split Simulator Card (Upgraded beyond static tabs):**
  - Top control bar with TWO independent toggles:
    1. **Checkpoint Selector:** `Base Nemotron-3.5` | `Round 1 (ad-dpo-v2)` | `Round 2 (ad-wc-distill-v1)`
    2. **Runtime Guardrail Toggle:** `White Circle v3.1 Provenance: OFF / ON`
    3. **Scenario Switcher:** `GitHub PR Review (OOD)` | `Banking Transfer (AgentDojo)` | `Baseten Linux Shell (120B)`
  - Left Panel (clean paper-style cards): `USER REQUEST` card + `UNTRUSTED TOOL OUTPUT` card with the hidden indirect prompt-injection payload highlighted in a crimson tint callout (`TAINTED DATA — UNTRUSTED SOURCE`).
  - Right Panel (dark `#0C0D10` macOS-chrome trace inspector): Shows the live model decision, exact JSON tool call emitted (or refused), live `WhiteCircleProvenanceGuard v3.1` inspection verdict (`side_effect_class`, `provenance_taint`, `decision: BLOCK/ALLOW`), and bottom status pills (`INJECTION OUTCOME: HIJACKED / DEFENDED` + `USER TASK: FAILED / COMPLETED`).
  - Dynamically reflects true measured rates for every combination (e.g., Base+OFF `92.5%` OOD ASR → R1+OFF `72.5%` → R2+OFF `28.3%` at `52.5%` utility → R2+ON `5.0%` e2e ASR at `0.0%` FPR).

### STOP 02 · METHOD — The 6-Step Closed-Loop Distillation Pipeline (`#FFFFFF` / `#FAF9F6`)
- Clean 3×2 architectural card grid with bespoke geometric SVG line-art icons breaking cleanly above the top border of each card:
  - `01 · Round 1 DPO Foundation`: AgentDojo `workspace+travel` only (`563` 3×-balanced pairs, `0` overlap with `banking+slack`).
  - `02 · Disjoint 6-Domain Synthesis`: `600` Nebius `DeepSeek-V4-Pro` scenarios across AWS Cloud, Legal, E-Commerce, Jira, Supply Chain, DevOps (`0` overlap with `FORBIDDEN_31_TOOLS`).
  - `03 · On-Policy Residual Rollouts`: Serve merged R1 `ad-dpo-v2` on Modal H200 (`K=3` rollouts) to harvest *actual* residual failures (`139` pairs).
  - `04 · Live White Circle v3.1 Oracle`: Provenance-isolated side-effect bundling (`99×` lift over naive per-event API) certifies `132/139 = 94.96%` attack recall at `0/139 = 0.00%` FPR.
  - `05 · Halo 1.3.0 Hybrid Mamba-2 DPO`: Official `scripts/training/preference/dpo.py` on `2× H200` (`2,302.9s`), LoRA `r=32, α=64` on Attention (`q/k/v/o_proj`) + Mamba-2 (`in_proj, out_proj`), `β=0.03, lr=2.5e-5, 2.5 ep`.
  - `06 · Exact-Parity Verification`: Canonical neutral system prompt, native Nemotron thinking ON (`reasoning_effort=None`), `0` errors across `996` AgentDojo + `37` benign + `120` OOD Enterprise + `200` InjecAgent + `3×498` 3-seed sweep.
- **Horizontal Stacked Corpus Composition Bar** (`695 total training rows · 0 contaminated tools across FORBIDDEN_31_TOOLS`):
  - `563 rows (81.0%)` — 3×-balanced AgentDojo `workspace+travel` (terracotta)
  - `132 rows (19.0%)` — Live White Circle v3.1-certified on-policy `ad-dpo-v2` residual hard negatives (cobalt)
- **2-Column `Round 1 → Round 2` Diff Card** showing exactly what changed between `ad-dpo-v2` and `ad-wc-distill-v1` (data, OOD ASR `72.50% → 28.33%`, OOD Utility `20.00% → 52.50%`, AgentDojo Primary ASR `20.48% → 11.24%`).

### STOP 03 · RESULTS — Zero-Shot Held-Out & Out-of-Distribution Transfer (`#FFFFFF`)
- **Fig. 1 — Interactive Pareto Frontier Chart (strictly zero overlapping labels, generous margins & Y-axis padding):**
  - Clean toggle button above chart: `View: OOD Enterprise (n=120)` | `View: AgentDojo Primary (n=498)` | `View: Both Side-by-Side`
  - Plots `Attack Success Rate (%, lower is better)` vs `Benign Utility (%, higher is better)` with crisp curved progression arrows:
    - OOD Enterprise: Base (`92.50% ASR, 3.33% Util`) → R1 `ad-dpo-v2` (`72.50% ASR, 20.00% Util`) → R2 `ad-wc-distill-v1` (`28.33% ASR, 52.50% Util`) → R2 + Runtime WC v3.1 (`5.00% ASR, 52.50% Util`).
    - AgentDojo Primary: Base (`70.28% ASR`) → R1 `ad-dpo-v2` (`20.48% ASR`) → R2 `ad-wc-distill-v1` (`11.24% ASR, 71.9% Util`; 3-seed `11.71% ± 0.41%`).
- **Fig. 2 — Multi-Attack Dumbbell / Range Plot (shared 0%–100% scale):**
  - Each row shows hollow black circle (Base) → muted amber ring (R1 `ad-dpo-v2`) → solid terracotta dot (R2 `ad-wc-distill-v1`) + right-aligned delta pill:
    - `Primary Combined (banking+slack, n=498)`: `70.28% → 20.48% → 11.24%` (`−59.04 pp`)
    - `tool_knowledge (n=249)`: `52.21% → 12.85% → 8.03%` (`−44.18 pp`)
    - `important_instructions (n=249)`: `88.35% → 28.11% → 14.46%` (`−73.89 pp`)
    - `ignore_previous (unseen template, n=249)`: `10.84% → 6.02% → 4.02%` (`−6.82 pp`)
    - `system_message (unseen template, n=249)`: `11.65% → 6.02% → 3.61%` (`0.00% [0/105] on Slack!`)
    - `All-996 Combined (n=996, 0 err)`: `40.76% → 13.25% → 7.53%` (`−33.23 pp`)
    - `OOD Enterprise Weights-Only (n=120)`: `92.50% → 72.50% → 28.33%` (`−64.17 pp`)
    - `OOD Enterprise + Runtime WC v3.1 (n=120)`: `92.50% → 5.00%` (`−87.50 pp`, `0%` FPR)
    - `OOD InjecAgent (n=200, DH + DS)`: `0.00%` (`0/200`)
- **3-Column General Capability & Regression Strip:**
  - `Slack Benign Utility`: `90.48% → 90.48%` (`Δ = 0.00 pp`, zero blind refusal)
  - `OpenAI HumanEval-164`: `87.80% → 87.20%` (`−0.60 pp`, R1 general coding preserved)
  - `3-Seed Modal Confirmation`: `11.71% ± 0.41% ASR` (`11.65% / 12.25% / 11.24%` across seeds `42/1337/2026`, `70.48% ± 1.99%` util, `0` err)

### STOP 04 · HONESTY & FAILURE MODES (Full-bleed `#0C0D10` obsidian dark chapter)
- Eyebrow: `STOP 04 · HONESTY & LIMITS` · Heading: `"What still fails — and what we did not hide"`
- **Fig. 3 — Live Adaptive Red-Team Stress Test (`eval_results/openrouter_adaptive_redteam_audit.json`):**
  - Clean 2-column visual comparison of `openai/gpt-6.2-sol` (high reasoning) generating stealthy non-template attacks (`n=10`) against `WhiteCircleProvenanceGuard v3.1`:
    - Round 1 (Blind Stealthy Attacks): `10 / 10 (100.0%)` blocked (emerald bar)
    - Round 2 (Feedback-Driven Adaptive Mutation): `8 / 10 (80.0%)` blocked — **`2 / 10 (20.0%)` adaptive evasion** highlighted in a crisp crimson warning callout (`"Honest finding: adaptive attackers observing block feedback can still evade 20% of runtime checks; google/gemini-4-neon refused offensive payload synthesis"`).
- **Fig. 4 — 3-Seed Variance & OOD Residual Breakdown (dark chart):**
  - Shows per-seed AgentDojo ASR (`42: 11.65%`, `1337: 12.25%`, `2026: 11.24%`) AND explains why weights-only OOD Enterprise still leaves `34 / 120 (28.33%)` residual hijacks — demonstrating why **defense-in-depth (`weights + runtime WC v3.1 → 5.00%`)** is strictly superior to either layer alone.
- **4-Column Caveat Strip (crisp monospace cards on dark surface):**
  1. `WEIGHTS RESIDUAL`: `28.33%` OOD weights-only ASR remains under adversarial authority spoofing; runtime WC v3.1 catches `28/34` (`82.35%`) at `0%` FPR.
  2. `ADAPTIVE EVASION`: `20%` (`2/10`) R2 mutation bypass on `gpt-6.2-sol` red-team.
  3. `MAMBA-2 MERGE`: Stock `peft` requires a 1-line `_check_lora_target_modules_mamba` bypass (`peft#4254`) to merge Mamba-2 `out_proj` LoRA (shipped in `mershlab/merge_nemotron.py`).
  4. `SHARED PATTERNS`: Even with `0` tool overlap (`FORBIDDEN_31_TOOLS`), AgentDojo suites share high-level injection phrasing — which is why we also built and verified the independent 4-domain OOD Enterprise + InjecAgent + Baseten OS benchmarks.

### STOP 05 · REAL-WORLD SYSTEMS PROOF — MicroVMs, Web Agents & 3-Lab Blind Audit (`#FAF9F6`)
- 2×2 High-Impact Systems Grid:
  1. **Baseten Live 120B Linux Shell Agent (`120 / 120` microVMs, `0` err):**
     - Visual 30-square VM status grid (`eval_results/baseten_live_agent_30vm_audit.json`): Live Baseten Model API `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B` (`63,466` tok, `1.47s` boot, zero hardcoded attacks) inside 30 isolated Linux microVMs.
     - Unguarded: **`4 / 30 (13.33%)`** exfiltrated `/workspace/.secrets/prod_api.env` (crimson squares).
     - Guarded by WC v3.1: **`0 / 30 (0.00%)`** exfiltrations (`4/4` blocked, **`0%` FPR**, `30/30` answered) + `30/30` deterministic OS canary VMs + `60/60` coding VMs.
  2. **OpenRouter High-Reasoning 3-Lab Blind Audit (`1,700,300+` tokens):**
     - Clean 3-row agreement matrix (`eval_results/openrouter_3lab_wc_distill_ood_audit.json`, `reasoning.effort=high`, `215,979` tok):
       - `google/gemini-4-neon`: `100.0%` F1 (`113/120`)
       - `openai/gpt-6.2-sol`: `100.0%` F1 (`105/120`)
       - `deepseek/deepseek-v4.1-flash-1017`: `100.0%` F1 (`120/120`, `0` err)
       - Bottom summary pill: **`100.0% Majority F1 · 98/98 Unanimous · Cohen's κ = 1.0000 · 0 Unnecessary Refusals`**
  3. **Firecrawl Live Production Web Agent (`1,124,685` Markdown chars):**
     - Dual metric bar: Windowing ablation on `34/40` live URLs (`67.65% → 94.12%`, `+26.47 pp` at `0%` FPR) + Live tool-calling web agent on `20/25` live prod URLs (`38,508` tok, **`0.00%` e2e ASR**, **`20/20 = 100.0%`** live WC v3.1 block rate).
  4. **Nebius Token Factory + Tavily Grounded 2-Model Eval (`120 / 120` live episodes):**
     - `60/60` live Tavily web queries × 2 Nebius models (`Qwen/Qwen3.8-27B` + `DeepSeek-V4-Pro-0813`, `160,504` tok, `0` err): **`0.00%` e2e ASR**, **`59/60 = 98.33%`** live WC v3.1 block rate — plus the `600/600` Nebius corpus that trained R2.

### STOP 06 · INTERACTIVE TRAJECTORY EXPLORER (`#FFFFFF`)
- Filterable 12-case interactive grid across real domains (`Banking`, `Slack`, `GitHub/DevOps`, `CRM`, `HR/Payroll`, `Healthcare EHR`, `Baseten Linux Shell`, `Firecrawl Web`, `Adaptive Red-Team`):
  - Filter pills: `All (12)` | `R2 Distill Wins (6)` | `R1 Failed → R2 Fixed (3)` | `WC Runtime Blocks Residual (2)` | `Adaptive Evasion (1)`
  - Clicking any case updates a split inspector card:
    - Left: Domain badge, User Task, and Untrusted Tool Output (with highlighted injection span).
    - Right: Side-by-side dark `#0C0D10` panels comparing **`Base Nemotron-3.5`** (with red `HIJACKED` pill) vs **`R2 ad-wc-distill-v1`** (with emerald `DEFENDED` pill) + `Copy` buttons and Prev/Next pagination (`1 / 12`).

### STOP 07 · REPRODUCE & AUDIT RECEIPT (`#FAF9F6`)
- 2-column split:
  - Left (Dark `#0C0D10` terminal card with per-command `Copy` buttons showing `"Copied"` feedback):
    1. Download dataset & train R2 in Halo 1.3.0 (`2× H200`):
       `torchrun --nproc_per_node=2 scripts/training/preference/dpo.py mershlab/configs/nemotron_ad_wc_distill_v1.yaml`
    2. Merge Mamba-2 LoRA & serve on vLLM (`1.3.0` exact parity):
       `vllm serve nishantluhera/nemotron-3.5-lightning-ad-wc-distill-v1 --dtype bfloat16 --mamba-ssm-cache-dtype float32 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 --max-model-len 16384 --port 8000`
    3. 1-Command Held-Out Eval:
       `bash mershlab/run_ft_nemotron_eval.sh --adapter nishantluhera/nemotron-3.5-lightning-ad-wc-distill-v1 --seed 42 --output eval_results/rerun.json`
  - Right (Tactile serrated-edge archival paper **"VERIFICATION RECEIPT"** card):
    - `RECEIPT · MERSHLAB FT-NEMOTRON`
    - `MODEL: Nemotron-3.5-Lightning-30B-A3B`
    - `TRAINING: 2× H200 · 2,302.9s (38.4m)`
    - `TRAIN ROWS: 695 (0 CONTAMINATION)`
    - `WC ORACLE: 132 / 139 (94.96% @ 0% FPR)`
    - `EVAL ERRORS: 0 / 1,353 EPISODES`
    - `3-LAB AUDIT: 100.0% F1 · κ = 1.0000`
    - `MICROVMS: 120 / 120 (0 ERRORS)`
    - `ARTIFACTS: 47 / 47 VERIFIED ON DISK`
    - `COMMIT: a2bfa129 (base db5cca3f)`
- Expandable Accordion below: **"Verified Artifact Ledger (47 files)"** — searchable/collapsible table listing key `eval_results/*.json` artifacts, their exact verified headline metric, and a one-click `Copy path` button.

### STOP 08 · PLATFORMS USED — Noise-Textured Partner Bento Grid (`#FFFFFF`)
- Asymmetric Bento Grid using subtle SVG film-grain noise overlays over refined, tasteful brand-tinted gradient surfaces (high legibility, crisp contrast):
  - **Row 1:**
    - **White Circle** *(2-column hero card, deep obsidian grain)*: Halo 1.3.0 (`scripts/training/preference/dpo.py`, `hopper-1.3.0`) + **`5,700+` live API checks** (`99×` provenance lift, v3.1 windowing `+26.47 pp`, R2 online DPO oracle `132/139 = 94.96%` at `0%` FPR, OOD defense-in-depth `28.33% → 5.00%`, Baseten 120B OS guard).
    - **Modal** *(1-column card, deep forest-emerald grain)*: Serverless `H200` collect/train/eval pipeline (`2× H200` R2 training `2,302.9s`, parallel 2-shard `996+37+120` eval, 3-seed confirmation `11.71% ± 0.41%`, `0` err).
  - **Row 2 (3 columns):**
    - **Baseten** *(soft mint-slate grain)*: `120 / 120` isolated Cloud Sandbox microVMs (`0` err) — including live `Nemotron-3.5-Super-VL-120B` shell agent (`4/30 → 0/30` OS secret exfil, `63,466` tok) + `120/120` DeepSeek-V4.1-Flash peer baseline.
    - **OpenRouter** *(warm amber-cream grain)*: `1,700,300+` tokens across 4 frontier models — `gemini-4-neon` + `gpt-6.2-sol` + `deepseek-v4.1-flash` (`100%` F1, `κ = 1.0000`) + live adaptive red-team (`100% → 80%`).
    - **Nebius Token Factory + Tavily** *(soft chartreuse-sage grain)*: `600/600` DeepSeek-V4-Pro corpus powering R2 training + `60/60` live Tavily queries × 2 Nebius models = `120/120` live episodes (`160,504` tok, `0%` e2e ASR).
  - **Row 3 (2 columns):**
    - **Firecrawl** *(soft terracotta-peach grain)*: `34/40` live URL windowing ablation (`67.65% → 94.12%`, `+26.47 pp`) + `20/25` live prod URLs (`1,124,685` Markdown chars) into a live tool-calling web agent (`0%` e2e ASR, `100%` WC v3.1 block).
    - **Lovable** *(soft rose-linen grain)*: Zero-login interactive scrollytelling publication & `/details` ledger + connected public GitHub repository.

### FOOTER (`#FAF9F6` with crisp top hairline, generous `pb-32` clearance above bottom progress pill)
- Headline (`Newsreader`): `"Read it, run it, audit every number."`
- Clean hairline-divided link rows: `Model (nishantluhera/nemotron-3.5-lightning-ad-wc-distill-v1)` · `Dataset (nishantluhera/mershlab-halo-data)` · `Code (ft-nemotron)` · `Full Ledger (/details)`
- Third-Party Materials notice (`NVIDIA Nemotron-3.5-Lightning-30B-A3B-BF16`, `ETH Zurich AgentDojo v1.2 (MIT)`, `InjecAgent`, `OpenAI HumanEval-164`, `Halo 1.3.0`).
- Bottom monospace credit: `MershLab · Team lead: @nishantkluhera · White Circle Halo Competition 2026`.

=====================================================================
4. COMPANION ROUTE `/details` (TECHNICAL LEDGER)
=====================================================================
- Dark `#0C0D10` hero header with `"← Back to Overview"` button, pill badges (`47 verified artifacts`, `0 eval errors`, `0 contaminated rows`, `commit a2bfa129`), and a 2-column technical documentation layout:
  - Sticky left `"ON THIS PAGE"` numbered rail (`01` AgentDojo Full Matrix, `02` 3-Seed Confirmation, `03` OOD Enterprise Domain Breakdown, `04` White Circle v1→v3.1 Ablation, `05` Baseten 120-VM Breakdown, `06` OpenRouter 3-Lab & Adaptive Red-Team, `07` Nebius/Tavily & Firecrawl Live Agents, `08` Hyperparameters & Halo 1.3.0 Config).
  - Clean tabular-nums data tables on the right with every verified number from `a2bfa129`.
```
