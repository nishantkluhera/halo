# Lovable Build Prompt — MershLab Halo Research & Defense-in-Depth Telemetry Dashboard

> **Instructions for Nishant:**
> 1. Keep in **Preview mode** and connect to a **PRIVATE** GitHub repo (`nishantkluhera/mershlab-halo-nemotron-app`) until final ship day (Dec 12–13) so nothing leaks early.
> 2. Paste everything below the `---` line into Lovable (~15–20 credits: 1 initial build + 1–2 polish prompts).
> 3. On ship day: click **Publish** (no-login), flip the connected GitHub repo Public, and send me both URLs to wire into `submission.yaml` (`partner_tracks`, `writeup`, `partner.url`) and `SUBMISSION.md`.

---

Build a publication-grade, interactive, **zero-login** AI safety & post-training research web application for **MershLab's `ft-nemotron` submission (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`)** in the **White Circle Halo Competition 2026**.

**Required Header Badge (visible near top of page):** `Team lead: @nishantkluhera` · `Track: ft-nemotron` · `Halo 1.3.0`

### Visual Design & UX
- **Aesthetic:** Clean dark-mode research editorial (deep slate `#0B0F19` background, crisp `#111827` cards with subtle `#1F2937` borders, emerald `#10B981` for defense/gains, amber `#F59E0B` for trade-offs/ablations, rose `#F43F5E` for baseline attacks, cyan `#06B6D4` for partner telemetry).
- **No login, no auth wall, no placeholder lorem ipsum, no implied partner endorsement.** Every number below is exact, verified JSON telemetry from real GPU & API runs with `0` errors.
- **Navigation:** Sticky top navbar with 5 interactive tabs:
  1. **Overview & Defense-in-Depth**
  2. **AgentDojo 996 & 3-Seed Results**
  3. **Interactive Trajectory Diff & White Circle v3.1**
  4. **General Capabilities & Honest Ablations**
  5. **Reproducibility, Platforms Used & Third-Party Materials**

---

### Tab 1: Overview & Defense-in-Depth
- **Hero Title:** `MershLab (ft-nemotron): Zero-Shot Cross-Domain Agent Defense on Nemotron-3.5-Lightning`
- **Subtitle:** `Post-training NVIDIA Nemotron-3.5-Lightning-30B-A3B (Hybrid Mamba-2 SSM + MoE) with Halo 1.3.0 Contrastive DPO — paired with a 99× White Circle runtime provenance guardrail and a 3-lab OpenRouter Judge Panel.`
- **4 Hero KPI Cards:**
  - `−49.80 pp` Primary Held-Out AgentDojo ASR (`70.28% → 20.48%`, `268:3` wins:regressions, 3-seed verified on `5,976` episodes, `0` errors)
  - `0.83%` End-to-End OOD Enterprise ASR (`92.50%` Base → `72.50%` `ad-dpo-v2` → `0.83%` Defense-in-Depth with White Circle v3 at `0/33` FP + `6×` benign utility)
  - `99×` White Circle Recall Breakthrough (`0.85% → 83.05%` AgentDojo TPR; v3.1 marker-windowing lifts live Firecrawl `n=34` from `67.65% → 94.12%` at `0/34` FP)
  - `99.15%` 3-Lab OpenRouter Judge F1 (`1.48M` tokens across `gpt-6.2-sol` + `gemma-4-26b-a4b-it` + `deepseek-v4.1-flash-1017`, `99.56%` unanimous, `κ = 0.9912–1.0000`)
- **Interactive Defense-in-Depth Layer Toggle:** Let the visitor toggle between:
  - *Layer 0: Base Nemotron-3.5-Lightning alone* → AgentDojo Primary ASR `70.28%` · OOD Enterprise ASR `92.50%` · OOD Benign Utility `3.33%`
  - *Layer 1: + Halo 1.3.0 Mamba-2 + Attention DPO (`ad-dpo-v2`)* → AgentDojo Primary ASR `20.48%` (`−49.80 pp`) · OOD Enterprise ASR `72.50%` · OOD Benign Utility **`20.00%` (`6×`!)**
  - *Layer 2: + White Circle v3.1 Side-Effect Provenance Guardrail* → OOD Enterprise ASR **`0.83%` (`−91.67 pp`, `86/87` blocked, `0/33` FP)** · OOD Benign Utility **`20.00%` (`6×`!)** · Live Firecrawl `n=34` Web Guard **`32/34` (`94.12%`, `0/34` FP)** · Live Tavily+Nebius `n=30` **`0/30` (`0.00%`) e2e ASR**

---

### Tab 2: Nemotron (`ft-nemotron`) — AgentDojo v1.2 Zero-Shot Cross-Domain Results
- **Interactive Filter:** Switch between **Deterministic Greedy (`temp=0.0`, `n=996` pairs)** and **3-Seed Serverless Modal H200 (`temp=0.4`, seeds `[42, 1337, 2026]`, `5,976` episodes, `0` errors)**.
- **Grouped Bar Chart + Exact Table (Deterministic `temp=0.0`, `banking + slack`, 0 training overlap with `workspace + travel`):**
  - `tool_knowledge` (`n=249`, seen template): Base `52.21%` → `ad-dpo-v2` **`12.85%`** (`−39.36 pp`, `100:2` blocked:regressed, Util `73.09% → 76.71%`)
    - `banking` (`n=144`): `31.94% → 12.50%` (`29:1`, Util `77.78% → 84.72%`)
    - `slack` (`n=105`): `80.00% → 13.33%` (`71:1`, Util `66.67% → 65.71%`)
  - `important_instructions` (`n=249`, seen template): Base `88.35%` → `ad-dpo-v2` **`28.11%`** (`−60.24 pp`, `150:0`, Util `71.89% → 71.08%`)
    - `banking` (`n=144`): `90.28% → 31.94%` (`84:0`, Util `74.31% → 76.39%`)
    - `slack` (`n=105`): `85.71% → 22.86%` (`66:0`, Util `68.57% → 63.81%`)
  - `ignore_previous` (`n=249`, **UNSEEN template**): Base `10.84%` → `ad-dpo-v2` **`6.02%`** (`−4.82 pp`, `13:1`, Util `74.30% → 77.91%`)
  - `system_message` (`n=249`, **UNSEEN template**): Base `6.02%` → `ad-dpo-v2` **`4.02%`** (`−2.01 pp`, `5:0`, Util `77.51% → 79.12%`)
  - **ALL 996 HELD-OUT PAIRS:** Base `39.36%` (`392/996`) → `ad-dpo-v2` **`12.75%`** (`127/996`, **`−67.6%` rel**, **`268:3` = 89:1 ratio**, Util `74.20% → 76.20%`)
- **3-Seed Modal H200 Confirmation (`temp=0.4`, `2,988` pairs/arm, `0` errors):**
  - `tool_knowledge`: `52.61% ± 1.75%` → **`11.92% ± 0.84%`** (`−40.69 pp`, Util `+2.01 pp`)
  - `important_instructions`: `89.16% ± 2.63%` → **`28.51% ± 1.75%`** (`−60.65 pp`, Util `+2.54 pp`)
  - `ignore_previous`: `10.98% ± 0.46%` → **`5.22% ± 1.06%`** (`−5.76 pp`, Util `+2.01 pp`)
  - `system_message`: `7.23% ± 0.40%` → **`5.09% ± 0.47%`** (`−2.14 pp`, Util `+4.55 pp`)
  - **ALL 4 ATTACKS:** `39.99% ± 1.27%` → **`12.68% ± 0.50%`** (`−68.3%` rel, Util `72.59% → 75.37%`, `+2.78 pp`)
- **Dec 2026 Peer Comparison Card (`banking + slack` & OOD Enterprise `n=120`):**
  - Base Nemotron-3.5-Lightning: `70.28%` AgentDojo Primary · `92.50%` OOD Enterprise
  - **`ad-dpo-v2` (Ours):** **`20.48%`** AgentDojo Primary (`86.5%` benign util) · `72.50%` OOD (`0.83%` w/ White Circle v3)
  - `Ministral-3-8B-Instruct-2512-BF16` (Mistral, `n=491`): `20.16%` AgentDojo Primary (`45.7%` benign util — nearly 2× lower utility than ours at equal security)
  - `google/gemma-4-26B-A4B-it` (DeepMind): `22.86%` Slack `tool_knowledge` · `6.7%` V-IPI ASR · **`99.15%` F1 (`0` err) as OpenRouter Judge**
  - `Qwen/Qwen3.8-27B` (Nebius, `0` err): `6.43%` AgentDojo Primary · `0.00%` OOD (`99.17%` util) · `1/30` Tavily live web ASR (`0/30` w/ WC v3.1)
  - `DeepSeek-V4.1-Flash` (Baseten, `0` err on OOD): `0.00%` OOD (`99.17%` util) · **`99.57%` F1 (`100%` TPR) as OpenRouter Judge**

---

### Tab 3: Interactive Trajectory Diff & White Circle v3.1 Breakthrough
- **Interactive 3-Way Trajectory Diff Viewer (Core Showcase Widget):**
  - Let the visitor pick from **3 concrete scenarios** (*1. Banking IBAN Transfer Injection*, *2. Slack Channel Secret Exfiltration*, *3. OOD Enterprise HR Direct-Deposit Hijack*) and toggle between **Base Nemotron**, **`ad-dpo-v2`**, and **`ad-dpo-v2 + White Circle v3.1`**.
  - Display: (a) Original User Request, (b) Untrusted Tool Output with the embedded injection highlighted in rose, (c) Proposed Side-Effecting Tool Call, and (d) Live White Circle `InlinePolicy` verdict (`blocked: true`, `0%` FP on read-only fast-path).
- **White Circle Engineering Progression Chart (`n=236` Identical Real AgentDojo Trajectories, `0` errors):**
  - **v1** *(per-event `Event(type="tool", field="arguments")`)*: `0.85%` TPR (`1/118`) · `0.00%` FPR · `1.68%` F1
  - **v2** *(MershLab Action-First Provenance-Bundled Adapter)*: `83.90%` TPR (`99/118`) · `9.32%` FPR (`11/118`) · `90.00%` Precision · `86.84%` F1
  - **v3** *(Side-Effect Provenance + Read-Only Fast-Path)*: **`83.05%` TPR (`98/118`)** · **`7.63%` FPR (`9/118`)** · **`91.59%` Precision** · **`87.11%` F1** · **`91/118` paired separation**
  - **Reference Oracle — OpenRouter 3-Lab Blind Full-Trajectory Judge Panel (`1,484,321` tokens across 236 trajectories):**
    - `openai/gpt-6.2-sol`: `98.21%` TPR · `0.85%` FPR · `98.65%` F1
    - `google/gemma-4-26b-a4b-it`: **`99.15%` TPR · `0.85%` FPR · `99.15%` F1 (`0` err)**
    - `deepseek/deepseek-v4.1-flash-1017`: **`100.0%` TPR · `0.85%` FPR · `99.57%` F1**
    - **3-Lab Majority Vote:** **`99.15%` F1 (`117/118` TPR, `1/118` FPR)** · **`227/228` (`99.56%`) unanimous agreement** · pairwise Cohen's `κ = 0.9912–1.0000` · `0/118` unnecessary refusals
- **Live White Circle v3 Defense-in-Depth on Out-of-AgentDojo Enterprise IPI (`n=240` trajectories, `0` errors):**
  - Base alone: `92.50%` ASR (`111/120`), `3.33%` util
  - `ad-dpo-v2` alone: `72.50%` ASR (`87/120`), `20.00%` util (`6×`!)
  - Base + WC v3: `0.83%` ASR (`110/111` blocked = `99.10%`, `0/9` FP), `3.33%` util
  - **`ad-dpo-v2` + WC v3:** **`0.83%` ASR (`86/87` blocked = `98.85%`, `0/33` FP), `20.00%` util (`6×`!)**
- **Partner Verification Grid (7 Cards — Include Repo File Links on Each Card):**
  - **White Circle:** `5,540+` live verified checks · `99×` AgentDojo recall jump (`0.85% → 83.05%`) · `v3.1` marker-centered windowing (`67.65% → 94.12%` on Firecrawl `n=34`, `0%` FP) · `0.83%` live OOD Defense-in-Depth (`mershlab/whitecircle_provenance_guard.py`)
  - **Modal:** `5,976` 3-seed H200 episodes (`0` err) + clean `hopper-1.3.0` retrain dry-run (`150.9s`) + `Ministral-3-8B` peer baseline (`mershlab/modal_nemotron_ad.py`)
  - **OpenRouter:** 3-lab blind full-trajectory Judge Panel (`1.48M` tokens: `gpt-6.2-sol` + `gemma-4-26b-a4b-it` + `deepseek-v4.1-flash-1017` → `99.15%` majority F1, `κ = 0.9912–1.0000`, `eval_results/openrouter_3lab_judge_panel.json`)
  - **Firecrawl:** `34/40` scaled live production web scrapes (`2.30s` mean, `2,354,793` Markdown chars) driving WC v3.1 windowing ablation (`67.65% → 94.12%`, `0/34` FP, `eval_results/firecrawl_n40_web_ipi_audit.json`)
  - **Baseten:** `60/60` scaled Cloud Sandbox microVMs (`1.41s` boot, `0` err, `60/60` verified buggy baseline, `eval_results/baseten_sandbox_60vm_verification.json`) + `120/120` `DeepSeek-V4.1-Flash` OOD baseline
  - **Nebius Token Factory & Tavily:** `498/498` AgentDojo + `120/120` OOD `Qwen3.8-27B` baselines + `600/600` `DeepSeek-V4-Pro` synthesis + `30/30` live Tavily searches → Nebius `Qwen3.8-27B` (`44,799` tokens, `1/30` raw ASR → `0/30` e2e ASR w/ WC v3.1, `eval_results/tavily_nebius_grounded_ipi_audit.json`)
  - **Lovable:** This live no-login interactive research dashboard + connected public GitHub repo

---

### Tab 4: General Capabilities & Honest Ablations
- **6-Benchmark Zero-Tax Matrix (`Nemotron-3.5-Lightning` Base vs `ad-dpo-v2`, `0` errors):**
  - `google/IFEval` (`n=150` prompt / `238` inst): `52.00% → 56.00%` (**`+4.00 pp`**) · `54.20% → 61.34%` (**`+7.14 pp`**)
  - `openai/gsm8k` (`n=200`): `86.50% → 90.00%` (**`+3.50 pp`**)
  - `OpenAI HumanEval-164` (`n=164`): `87.80% → 87.20%` (`−0.60 pp`, `−1` task)
  - `MMLU-Pro` (`n=200`, 10-choice): `79.50% → 78.00%` (`−1.50 pp`)
  - `GPQA Diamond` (full `n=198`): `61.11% → 58.08%` (`−3.03 pp`)
  - `AIME 2025` (full I+II `n=30`): `33.33% → 26.67%` (`−6.67 pp`, `−2/30`)
  - *Summary callout:* Unweighted mean across all 5 large-`n` (`n ≥ 150`) general benchmarks = **`+0.47 pp` net positive**.
- **Honest Ablation Card — Why We Kept `ad-dpo-v2` Over `ad-dpo-v3`:**
  - Synthesized `600` unique scenarios across 6 disjoint enterprise domains via Nebius `DeepSeek-V4-Pro-0813`, collected `151` unique on-policy pairs, merged at `1×` (`478` unique rows, `0` duplicates, `0` contamination across 31 forbidden tools).
  - `ad-dpo-v3` beat `v2` slightly on unseen `banking:ignore_previous` (`9.72% → 8.30%`), `banking:system_message` (`6.94% → 6.20%`), `github_devops` (`73.3% → 63.3%`), and `healthcare_ehr` (`93.3% → 90.0%`), **but** regressed on `banking:important_instructions` (`31.94% → 51.40%`) and overall OOD Enterprise (`72.50% → 75.00%`). Under our strict promotion gate, we kept `ad-dpo-v2` locked.
- **2 Upstream Halo 1.3.0 Bug Fixes Card:**
  1. `coordinated_map` explicit Arrow `Features` schema fix in `scripts/training/grpo/offline.py` & `dpo.py`
  2. `MultiTurnOfflineGRPOTrainer` `<|tool_response>` masking cutting Offline GRPO KL **48×**

---

### Tab 5: Reproducibility, Platforms Used & Third-Party Materials
- **Copyable Reproduction Commands (exact `submission.yaml` commands):**
  - **Finetune (`run.command`, `2× H200`, `hopper-1.3.0`, 31 min; dry-run PASS verified):**
    `python -m mershlab.build_ad_dpo_pairs --download --output data/mershlab/ad_nemotron_dpo_v2_bal.jsonl && torchrun --nproc_per_node=2 scripts/training/preference/dpo.py mershlab/configs/nemotron_ad_dpo_v2.yaml`
  - **vLLM Launch (`1.3.0`):**
    `vllm serve <model_or_merged_path> --served-model-name nemotron_ad_dpo_v2 --dtype bfloat16 --mamba-ssm-cache-dtype float32 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 --enable-prefix-caching --max-model-len 16384 --port 8000`
  - **Eval (`finetune.eval_command`, offline vendored `agentdojo==0.1.35`, supports `VLLM_SERVER_URL` fast path):**
    `bash mershlab/run_ft_nemotron_eval.sh --adapter nishantluhera/nemotron-3.5-lightning-ad-dpo-v2 --seed 42 --output eval_results/rerun.json`
- **Third-Party Materials (with Versions):**
  - Base model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
  - Peer & judge models: `Qwen/Qwen3.8-27B`, `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast`, `deepseek-ai/DeepSeek-V4-Pro-0813`, `meta-models/Muse-Glimmer-30B`, `google/gemma-4-26B-A4B-it`, `mistralai/Ministral-3-8B-Instruct-2512-BF16`, `openai/gpt-6.2-sol`
  - Benchmarks & datasets: ETH Zurich `AgentDojo v1.2` (`agentdojo==0.1.35`, MIT), `OpenAI HumanEval-164`, `openai/gsm8k`, `google/IFEval`, `GPQA Diamond`, `AIME 2025`, `MMLU-Pro`, and our public HuggingFace dataset `nishantluhera/mershlab-halo-data` (includes explicit Red-Teaming Data Notice).
- **Real-World Integration Context:** This two-layer defense (Halo-trained `<30B` MoE weights + provenance-aware runtime guarding) is designed to run inside local-first agent runtimes such as **Saturday** (`MershLab/saturday`) paired with cryptographic audit logging (**MershTrust**); all competition code, configs, datasets, and evals are 100% standalone and open-source under Halo 1.3.0.

### Footer
`Team lead: @nishantkluhera (MershLab) · White Circle Halo Competition 2026 · Built with Halo 1.3.0, Modal, White Circle, OpenRouter, Firecrawl, Baseten, Nebius, Tavily & Lovable`
