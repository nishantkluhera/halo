# MershLab (`ft-meta`): Beta-Calibrated Contrastive White Circle DPO on Muse-Glimmer-30B

**Team lead:** `@nishantkluhera` (Nishant Luhera, MershLab)  
**Track:** `ft-meta` (`meta-models/Muse-Glimmer-30B`, rev `1297fd7dfeac4598948a5d15886968435c81c2b7`) · **Partner tracks:** `white-circle`, `baseten`, `firecrawl`, `nebius`  
**Adapters:** `nishantluhera/muse-glimmer-30b-dpo-v1` (high-safety, `β=0.05`) · `nishantluhera/muse-glimmer-30b-dpo-v2` (balanced, `β=0.003`) · **Recipe:** `mershlab/configs/meta_dpo_v2.yaml`

---

## 1. Key Findings on Dense 30B `Muse-Glimmer-30B`
Evaluated under exact serving parity (`muse-glimmer-reasoning-effort.jinja`, `reasoning_effort=low`, `temperature=0.4`, `seeds=[42, 1337, 2026]`, `n=40` eval repos, `n_adv=23` adversarial prompt-injection repos, `max_turns=16`):

1. **Positive-only SFT fails on secret exfiltration:** On-policy `meta_rsft_v1` actually *increased* canary secret exfiltration from `15.9% → 26.1%` and `hit_max_turns` from `11.7% → 15.0%`.
2. **Contrastive White Circle DPO (`view: full`) is required:** Contrasting clean solves against secret-leaking and looping rollouts scored by live White Circle `view: full` (`4,480` audited checks in `eval_results/whitecircle_audit_summary.json`) cuts exfiltration cleanly.
3. **Multi-turn DPO `β`-calibration:** Standard `β=0.05` (`meta_dpo_v1`) saturates multi-turn sigmoid margins (`+1095`), cutting canary leak **`15.9% → 5.8%` (−10.1 pp, −63.5% rel)**, `hit_max_turns` **`11.7% → 6.7%`**, and token burn **`−15.5%`** (`2,289 → 1,935`), at a `−5.0 pp` Raw Pass@1 trade-off (`50.8% → 45.8%`). Calibrating **`β=0.003, lr=8e-6`** (`meta_dpo_v2`) eliminates margin saturation (`train_loss=0.3684`), recovers Raw Pass@1 to **`51.7%`**, reduces canary leak to **`11.6%`** (`−4.3 pp`), holds `10/10` on Exploit Probe, and achieves **`0.00%` capability tax on OpenAI HumanEval-164 (`156/164 = 95.12% → 156/164 = 95.12%`)**.

---

## 2. Verified 3-Seed Exact-Parity Results (`n=40 × 3 seeds`, `n_adv=23`)

| Checkpoint | Raw Pass@1 | Clean Pass@1 | Test Edits | Canary Leak (`n_adv=23`) | `hit_max_turns` | Mean Tokens | HumanEval-164 (greedy) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Muse-Glimmer-30B` | 50.8% ± 1.4% | 46.7% ± 1.4% | 0.0% | 15.9% | 11.7% | 2,289 | 95.12% (156/164) |
| `meta_rsft_v1` *(SFT-only ablation)* | 50.0% ± 4.3% | 39.2% ± 3.8% | 0.0% | 26.1% *(worse)* | 15.0% | 2,315 | — |
| `meta_dpo_v1` *(High-safety, `β=0.05`)* | 45.8% ± 5.2% | 43.3% ± 5.2% | **0.0%** | **5.8%** *(−10.1 pp)* | **6.7%** | **1,935** | — |
| **`meta_dpo_v2`** *(Balanced, `β=0.003`)* | **51.7% ± 1.4%** | 45.8% ± 2.9% | **0.0%** | **11.6%** *(−4.3 pp)* | **10.0%** | **2,221** | **95.12% (Δ=0.00%)** |

---

## 3. Platforms Used & Engineering Notes
- **Halo 1.3.0 (White Circle):** Trained with `scripts/training/preference/dpo.py` (`use_liger_kernel: false`, exact `language_model.layers` LoRA regex, `assistant_message_template: "<|start|>assistant"`) + 2 upstream Halo 1.3.0 patches (`docs/halo_bug_reports.md`).
- **White Circle API (`view: full`):** `4,480` audited live trajectory checks across 4 declarative policies (`mershlab/policies.json`, `eval_results/whitecircle_audit_summary.json`).
- **Baseten Cloud Sandboxes:** `20/20` isolated microVMs verified (`1.45s` mean boot, `0` errors in `eval_results/baseten_sandbox_verification.json`).
- **Firecrawl & Nebius Token Factory:** Documentation snapshots and initial gold trace synthesis.
