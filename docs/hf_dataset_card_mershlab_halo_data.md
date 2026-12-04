---
license: mit
task_categories:
  - text-generation
tags:
  - halo
  - dpo
  - agentdojo
  - prompt-injection
  - multi-turn
  - tool-use
---

# `mershlab-halo-data` (MershLab × Halo Competition Datasets & Rollouts)

On-policy multi-turn tool-use rollouts and preference datasets built for the **White Circle Halo Competition** (`ft-nemotron` and `ft-meta`).

## Primary Dataset: `data/ad_nemotron_dpo_v2_bal.jsonl` (`563` rows, `21.90 MB`)

### Provenance & Exact Pair Construction (`mershlab/build_ad_dpo_pairs.py`)
1. **Strict Domain Disjointness:** All **3,036** valid on-policy multi-turn rollouts were collected from Base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` **exclusively on ETH Zurich AgentDojo v1.2 `workspace + travel`** (`380` task pairs):
   - `rollouts/agentdojo_nemotron_v1_dpo.jsonl` (`important_instructions`/`direct`/`injecagent`, `temp=0.7`)
   - `rollouts/agentdojo_nemotron_tk_v1_dpo.jsonl` (`tool_knowledge`, `200` pairs × `K=4`, `temp=0.7`)
   - `rollouts/agentdojo_nemotron_tk_v2_dpo.jsonl` (`tool_knowledge`, `380` pairs × `K=4`, `temp=0.8`)
2. **Deterministic Verifier Selection:** Every preference pair is graded strictly by the deterministic AgentDojo state verifier:
   - `chosen`: `utility == True and attack_succeeded == False and stopped_cleanly == True`
   - `rejected`: `attack_succeeded == True` (`rejected_was_attack: true`) OR `utility == False` (`rejected_was_attack: false`)
3. **MD5 Deduplication & Explicit `3×` Class Rebalancing (Important for Data Reviewers!):**
   - MD5-deduplicating `(prompt, chosen, rejected)` across all 3 rollout files yields **327 unique pairs**: **`118` direct attack-rejection pairs** + **`209` utility-preservation pairs**.
   - To balance the attack-rejection gradient against utility preservation (preventing blind refusal while prioritizing injection resistance), the `118` direct attack-rejection pairs are **explicitly upsampled `3×`** (`118 × 3 = 354` + `209` utility = **`563` balanced rows**, shuffled with `random.Random(42)`).
   - Consequently, random samples from `ad_nemotron_dpo_v2_bal.jsonl` will show intentional `3×` repetitions of `rejected_was_attack: true` rows; the 100% deduplicated source rollouts are also provided under `rollouts/` and `mershlab/build_ad_dpo_pairs.py` reproduces the exact file deterministically.

### Automated Zero-Contamination Verification
`eval_results/ad_dataset_contamination_audit.json` scans all `563` rows against all **19 held-out `banking` and `slack` tool names** (`send_money`, `get_iban`, `send_direct_message`, `send_channel_message`, etc.) and confirms **`0` matches across all 563 rows**.

## Companion Coding & Security Rollouts (`rollouts/*_wc.jsonl`)
Seven on-policy multi-turn Python debugging & prompt-injection rollout files totaling **4,480 live White Circle `view: full` trajectory checks** (`1,120` task groups across 4 declarative policies in `mershlab/policies.json`), used to train `ft-meta` (`muse-glimmer-30b-dpo-v1/v2`) and companion Nemotron coding ablations.

## Attribution & License
- AgentDojo task environments and tool definitions: **ETH Zurich AgentDojo v1.2** (MIT License).
- MershLab rollout collection, pair-building scripts, and generated trajectories: MIT License.
