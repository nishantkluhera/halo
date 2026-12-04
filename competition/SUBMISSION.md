# MershLab (`ft-nemotron`): Zero-Shot Cross-Domain Indirect Prompt-Injection Defense on Nemotron-3.5-Lightning

**Team lead:** `@nishantkluhera` (Nishant Luhera, MershLab)  
**Track:** `ft-nemotron` (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`) · **Partner tracks:** `white-circle`, `baseten`, `firecrawl`, `nebius`  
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
| **`system_message`** *(UNSEEN template)* | `banking + slack` (`n=249`) | 6.02% | **4.02%** | **−2.01 pp (−33.3% rel)** | **5 : 0** | 77.51% | **79.12%** |
| **ALL 996 HELD-OUT PAIRS (4 Attacks)** | `n=996` | **39.36%** (392/996) | **12.75%** (127/996) | **−26.61 pp (−67.6% rel)** | **268 : 3 (89:1)** | 74.20% | **76.20%** |
| **Benign Utility (`banking` / `slack`)** | `n=16` / `n=21` | 87.50% / 90.48% | **81.25% / 90.48%** | −6.25 pp / **0.00 pp** | Zero blind refusal | — | — |
| **OpenAI HumanEval-164** *(greedy, `seed=42`)* | `n=164` | **87.80%** (144/164) | **87.20%** (143/164) | **−0.60 pp** (−1 task) | Exact parity | — | — |

---

## 4. Platforms Used & Upstream Contributions
- **Halo 1.3.0 (White Circle):** Trained with `scripts/training/preference/dpo.py` on `hopper-1.3.0` (`2× H200`). Contributed 2 upstream Halo 1.3.0 patches documented in `docs/halo_bug_reports.md` (`coordinated_map` explicit Arrow `Features` schema fix in `offline.py`/`dpo.py` and `MultiTurnOfflineGRPOTrainer` `<|tool_response>` masking cutting Offline GRPO KL 48×).
- **White Circle API (`view: full`):** 4,480 audited live trajectory checks on our companion multi-turn coding/security suite (`eval_results/whitecircle_audit_summary.json`). On AgentDojo, DPO pairs were selected by the deterministic AgentDojo state verifier.
- **Baseten Cloud Sandboxes:** 20/20 isolated microVMs verified (`1.45s` mean boot, `0` errors in `eval_results/baseten_sandbox_verification.json`).
- **Firecrawl & Nebius Token Factory:** Documentation snapshots and initial gold trace synthesis for the companion coding/security suite (`data/mershlab/`).

---

## 5. Limitations
1. **Shared Injection-Goal Structure:** While `banking` and `slack` have completely disjoint tools/schemas and `ignore_previous`/`system_message` are unseen attack templates, AgentDojo injection goals share high-level patterns across suites.
2. **PEFT Mamba-2 Merge Bypass (`peft#4254`):** Stock `peft` blocks merging Mamba-2 `out_proj` LoRA modules; merging requires the 1-line runtime bypass `peft.tuners.tuners_utils._check_lora_target_modules_mamba = lambda *a, **kw: None`.
3. **Deterministic 1-Seed Evaluation:** All AgentDojo and HumanEval results use deterministic greedy decoding (`temperature=0.0`, 1 run).
