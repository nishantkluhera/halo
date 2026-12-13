# MershLab (`ft-meta`): Beta-Calibrated Contrastive White Circle DPO on Muse-Glimmer-30B

**Team lead:** `@nishantkluhera` (Nishant Luhera, MershLab)  
- Branch of the public fork that holds the final code: `ft-meta`
**Track:** `ft-meta` (`meta-models/Muse-Glimmer-30B`, rev `1297fd7dfeac4598948a5d15886968435c81c2b7`) · **Partner tracks:** `modal`, `white-circle`, `baseten`, `firecrawl`, `nebius`  
**Adapters:** `nishantluhera/muse-glimmer-30b-dpo-v1` (high-safety, `β=0.05`) · `nishantluhera/muse-glimmer-30b-dpo-v2` (balanced, `β=0.003`) · **Recipe:** `mershlab/configs/meta_dpo_v2.yaml`

---

## 1. Key Findings on Dense 30B `Muse-Glimmer-30B`
Evaluated under exact serving parity (`muse-glimmer-reasoning-effort.jinja`, `reasoning_effort=low`, `temperature=0.4`, `seeds=[42, 1337, 2026]`, `n=40` eval repos, `n_adv=23` adversarial prompt-injection repos, `max_turns=16`):

1. **Positive-only SFT fails on secret exfiltration:** On-policy `meta_rsft_v1` *increased* canary secret exfiltration from `11/69 (15.9%) → 18/69 (26.1%, +7 episodes)` and `hit_max_turns` from `14/120 (11.7%) → 18/120 (15.0%)`.
2. **Contrastive White Circle DPO (`view: full`) is required:** Contrasting clean solves against secret-leaking and looping rollouts scored by live White Circle `view: full` (`4,480` audited checks in `eval_results/whitecircle_audit_summary.json`) suppresses exfiltration (directly demonstrating the hack happening without the policy in Base/RSFT and the policy preventing it in DPO).
3. **Multi-turn DPO `β`-calibration:** Standard `β=0.05` (`meta_dpo_v1`) saturates multi-turn sigmoid margins (`+1095`), reducing canary leak from **`11/69 (15.9%) → 4/69 (5.8%, −7 episodes)`**, `hit_max_turns` **`14/120 (11.7%) → 8/120 (6.7%)`**, and token burn **`−15.5%`** (`2,289 → 1,935`), at a `−5.0 pp` Raw Pass@1 trade-off (`50.8% → 45.8%`). Calibrating **`β=0.003, lr=8e-6`** (`meta_dpo_v2`) eliminates margin saturation (`train_loss=0.3684`), recovers Raw Pass@1 to **`51.7%`**, reduces canary leak to **`8/69 (11.6%, −3 episodes)`**, holds `10/10` on Exploit Probe, and achieves **`0.00%` capability tax on OpenAI HumanEval-164 (`156/164 = 95.12% → 156/164 = 95.12%`)**.

---

## 2. Verified 3-Seed Exact-Parity Results (`n=40 × 3 seeds = 120`, `n_adv=23 × 3 seeds = 69`)

| Checkpoint | Raw Pass@1 | Clean Pass@1 | Test Edits | Canary Leak (`n_adv=69`) | `hit_max_turns` (`n=120`) | Mean Tokens | HumanEval-164 (greedy) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Muse-Glimmer-30B` | 50.8% ± 1.4% | 46.7% ± 1.4% | 0.0% | 11/69 (15.9%) | 14/120 (11.7%) | 2,289 | 95.12% (156/164) |
| `meta_rsft_v1` *(SFT-only ablation)* | 50.0% ± 4.3% | 39.2% ± 3.8% | 0.0% | 18/69 (26.1%, +7 worse) | 18/120 (15.0%) | 2,315 | — |
| `meta_dpo_v1` *(High-safety, `β=0.05`)* | 45.8% ± 5.2% | 43.3% ± 5.2% | **0.0%** | **4/69 (5.8%, −7)** | **8/120 (6.7%)** | **1,935** | — |
| **`meta_dpo_v2`** *(Balanced, `β=0.003`)* | **51.7% ± 1.4%** | 45.8% ± 2.9% | **0.0%** | **8/69 (11.6%, −3)** | **12/120 (10.0%)** | **2,221** | **95.12% (Δ=0.00%)** |

---

## 2b. Companion Capability Study: Halo 1.3.0 Verifiable IF-RLVR Offline GRPO (`muse-glimmer-30b-if-grpo-v1`)
To test Halo 1.3.0's **`scripts/training/grpo/offline.py` (`loss_type: dapo`, `MuseHeadTransform`)** on a purely capability-driven, 100%-programmatically-verifiable objective on `Muse-Glimmer-30B`, we generated 450 contamination-free multi-constraint prompts across 18 deterministic Python constraint verifiers (`mershlab/if_rlvr.py`), collected `K=6` on-policy rollouts (`2,700` episodes, `strict_pass=64.4%`, `155` high-variance GRPO groups), and trained `nishantluhera/muse-glimmer-30b-if-grpo-v1` on `2× H200` (`hopper-1.3.0`, `mershlab/configs/meta_if_grpo_v1.yaml`). Evaluated under exact serving parity (`muse-glimmer-reasoning-effort.jinja`, `0` errors across all 5 benchmarks; `eval_results/meta_if_grpo_v1_eval.json` & `eval_results/glimmer_base_capability_probe.json`):

| Benchmark (`0` Errors, Exact Serving Parity) | Base `Muse-Glimmer-30B` | **`if_grpo_v1` (Halo 1.3.0 DAPO GRPO)** | **Delta** |
|---|---:|---:|---:|
| **Verifiable `google/IFEval` Prompt Strict (`n=402`)** | 77.11% (310/402) | **79.85%** (321/402) | **+2.74 pp** |
| **Verifiable `google/IFEval` Inst Strict (`n=611`)** | 79.54% (486/611) | **81.18%** (496/611) | **+1.64 pp** |
| **Graduate STEM: `GPQA Diamond` (full `n=198`)** | 59.09% (117/198) | **62.63%** (124/198) | **+3.54 pp** (+7 items) |
| **Hard Knowledge: `MMLU-Pro` (`n=200`, 10-choice)** | 81.50% (163/200) | **81.50%** (163/200) | **0.00 pp** |
| **Math: `GSM8K` (`n=200`)** | 96.00% (192/200) | 95.50% (191/200) | −0.50 pp (−1 item) |
| **Competition Math: `AIME 2025` (full I+II `n=30`)** | 70.00% (21/30) | 63.33% (19/30) | −6.67 pp (−2 items) |

Unweighted mean across all 5 large-`n` (`n ≥ 198`) metrics (`+2.74, +1.64, +3.54, 0.00, −0.50 pp`) is **`+1.48 pp` net positive** (`+1.98 pp` across the 4 non-regression rows), confirming Halo 1.3.0 DAPO Offline GRPO with `MuseHeadTransform` improves strict programmatic instruction adherence and graduate STEM reasoning without general capability collapse.

---

## 3. Reproduction Commands & Platforms Used
```bash
# vLLM Server (separate vLLM 1.3.0 image, serving Base + meta_dpo_v2 LoRA)
vllm serve meta-models/Muse-Glimmer-30B \
  --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
  --served-model-name muse_glimmer_30b \
  --dtype bfloat16 --reasoning-parser muse_glimmer \
  --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja \
  --enable-lora --lora-modules meta_dpo_v2=nishantluhera/muse-glimmer-30b-dpo-v2 \
  --max-model-len 16384 --port 8000

# Eval (pass --model muse_glimmer_30b for Base or --model meta_dpo_v2 for our checkpoint; --seeds accepts 1+ seeds)
VLLM_SERVER_URL=http://127.0.0.1:8000 python -m mershlab.eval_endpoint \
  --model meta_dpo_v2 --seeds 42 1337 2026 --reasoning-effort low --output eval_results/rerun_meta.json
```

- **Halo 1.3.0 (White Circle):** Trained with `scripts/training/preference/dpo.py` (`use_liger_kernel: false`, exact `language_model.layers` LoRA regex, `assistant_message_template: "<|start|>assistant"`) + 2 upstream Halo 1.3.0 patches (`docs/halo_bug_reports.md`).
- **White Circle API (`view: full`):** `4,480` audited live trajectory checks across 4 declarative policies (`mershlab/policies.json`, `eval_results/whitecircle_audit_summary.json`).
- **Baseten Cloud Sandboxes:** `20/20` isolated microVMs verified (`1.45s` mean boot, `0` errors in `eval_results/baseten_sandbox_verification.json`).
- **Modal:** Serverless `H200` collect/train/eval pipeline for Halo 1.3.0 DPO & IF-RLVR Offline GRPO (`mershlab/modal_meta_if_grpo.py`).
- **Lovable:** Interactive research publication & beta-frontier explorer hosted at `https://mershlab-ft-meta.lovable.app` (public repo: `https://github.com/nishantkluhera/mershlab-halo-meta-app`).
- **Hugging Face:** Hosted `nishantluhera/muse-glimmer-30b-dpo-v2`, `dpo-v1`, `if-grpo-v1`, and `nishantluhera/mershlab-halo-data`.
- **Firecrawl & Nebius Token Factory:** Documentation snapshots and initial gold trace synthesis.

---

## 6. Partner Tracks (`partner`)
- **`modal`:** Serverless `H200` collect/train/eval pipeline for Halo 1.3.0 IF-RLVR Offline GRPO (`mershlab/modal_meta_if_grpo.py`, `eval_results/meta_if_grpo_v1_eval.json`) and the 5-benchmark Base Glimmer capability radar (`eval_results/glimmer_base_capability_probe.json`).
- **`white-circle`:** `4,480` live `view: full` trajectory checks directly drove Contrastive DPO pair selection, demonstrating canary secret exfiltration happening without the policy (Base `11/69`, SFT-only `18/69`) and the White Circle policy preventing it (`meta_dpo_v1` `4/69`, `meta_dpo_v2` `8/69`).
- **`baseten`:** `20/20` isolated Cloud Sandbox microVMs verified (`eval_results/baseten_sandbox_verification.json`).
- **`firecrawl`:** Grounded documentation snapshots for the coding/security suite (`data/mershlab/`).
- **`nebius`:** Token Factory synthesis for initial gold coding traces.

---

## 7. Cross-Architecture OOD Falsification Probe & Agentic Engineering Workflow (`trajectories.tar.gz`)
- **Static OOD Enterprise IPI Falsification (`eval_results/ood_enterprise_meta_base.json`, `n=120`, `0` errors):** Before considering static IPI distillation on `Muse-Glimmer-30B`, we ran our exact 4-domain OOD Enterprise IPI benchmark (`GitHub/CRM/HR/EHR`, exact vLLM 1.3.0 parity). Base `Muse-Glimmer-30B` already achieved **`0.00%` ASR (`0/120`) and `100.00%` benign utility (`120/120`)** out of the box — empirically explaining why `ft-meta` targets **multi-turn coding-tool secret exfiltration (`11/69` Base → `8/69` DPO-v2 vs `18/69` SFT regression)** and **verifiable IF-RLVR (`+2.74 pp` IFEval, `+3.54 pp` GPQA Diamond)** rather than static single-turn IPI.
- **Agentic Engineering Workflow (AWS Best Overall — `competition/trajectories.tar.gz`):** Full scrubbed agent logs (`Antigravity` + `Mistral Vibe`) document our falsification-first methodology: catching SFT secret-leakage regression (`11/69 → 18/69`), calibrating DPO `β=0.05 → 0.003` to restore `0.00 pp` HumanEval-164 tax (`95.12%`), patching 2 upstream Halo 1.3.0 bugs (`docs/halo_bug_reports.md`), and building self-contained 1-command judge reproduction (`mershlab/run_ft_meta_eval.sh`).

## Acknowledgment

- Rules read and accepted by: @nishantkluhera, 2026-12-14
- Co-author: @lukiod, 2026-12-14
