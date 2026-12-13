# Agentic Workflow & Trajectory Index — Track `ft-mistral`

- **Archive:** `competition/trajectories.tar.gz` (sanitized, secret-scanned multi-track session log)
- **Agents Used:**
  1. **Antigravity (`gemini`)** — primary engineering, Halo 1.3.0 training/evaluation orchestration, Modal/Baseten/Daytona/Firecrawl/Nebius/OpenRouter pipelines, Lovable & HF Space writeups.
  2. **Mistral Vibe (`deepseek-v4-1-flash-1017`)** — independent adversarial judge & read-only auditor that verified artifact numeric parity, caught submission manifest discrepancies (reconciled Baseten initial VM count, Tavily/Firecrawl scaled counts, AIME regression reporting, denominator parity), and verified zero secrets / zero >10 MB files.
- **Track-Specific Verification Scope (`ft-mistral`):**
  - Config & training recipe: `mershlab/configs/ministral3_ad_wc_distill_v2_1gpu.yaml`
  - Evaluation harness: `mershlab/run_ft_mistral_eval.sh`
  - Verified artifacts tracked: `19` files (`0` missing, `0` evaluation errors)
