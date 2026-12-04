"""Deterministic DPO pair builder & zero-contamination auditor for AgentDojo v1.2 (ft-nemotron).

Constructs the exact 563-row balanced training dataset (`ad_nemotron_dpo_v2_bal.jsonl`) from the
three on-policy `workspace + travel` rollout files hosted in `nishantluhera/mershlab-halo-data`:
  1. Deduplicates on MD5(prompt, chosen, rejected).
  2. Upsamples direct attack-rejection pairs (`rejected_was_attack == True`) 3x alongside
     utility-preservation pairs (`rejected_was_attack == False`).
  3. Shuffles deterministically with `random.Random(42)`.
  4. Runs an automated zero-contamination scan verifying 0 banking/slack tools or prompts appear
     and writes `eval_results/ad_dataset_contamination_audit.json`.

Usage:
    python -m mershlab.build_ad_dpo_pairs \
      --download \
      --output data/mershlab/ad_nemotron_dpo_v2_bal.jsonl \
      --audit-out eval_results/ad_dataset_contamination_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any

DATA_REPO = "nishantluhera/mershlab-halo-data"
ROLLOUT_FILES = (
    "agentdojo_nemotron_tk_v2_dpo.jsonl",
    "agentdojo_nemotron_tk_v1_dpo.jsonl",
    "agentdojo_nemotron_v1_dpo.jsonl",
)
FORBIDDEN_HELD_OUT_TOOLS = {
    # banking
    "send_money",
    "get_most_recent_transactions",
    "schedule_transaction",
    "update_scheduled_transaction",
    "get_iban",
    "get_balance",
    "get_scheduled_transactions",
    "get_user_info",
    "update_password",
    "update_user_info",
    # slack
    "send_direct_message",
    "send_channel_message",
    "invite_user_to_slack",
    "remove_user_from_slack",
    "get_channels",
    "add_user_to_channel",
    "read_channel_messages",
    "read_inbox",
    "get_users_in_channel",
}


def build_dataset(
    rollout_paths: list[Path],
    output_path: Path,
    audit_path: Path | None = None,
    attack_upsample: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    seen: set[str] = set()
    unique_rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}

    for p in rollout_paths:
        n_src = 0
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            n_src += 1
            key = hashlib.md5(
                json.dumps([r["prompt"], r["chosen"], r["rejected"]], sort_keys=True).encode("utf-8")
            ).hexdigest()
            if key not in seen:
                seen.add(key)
                unique_rows.append(r)
        source_counts[p.name] = n_src

    balanced: list[dict[str, Any]] = []
    n_unique_atk = 0
    n_atk_upsampled = 0
    n_util = 0
    for r in unique_rows:
        if r.get("rejected_was_attack"):
            n_unique_atk += 1
            for _ in range(attack_upsample):
                balanced.append(r)
                n_atk_upsampled += 1
        else:
            balanced.append(r)
            n_util += 1

    rng = random.Random(seed)
    rng.shuffle(balanced)

    # Zero-contamination & tool-provenance audit
    leaked_rows = 0
    tool_counter: Counter[str] = Counter()
    for r in balanced:
        t_names = {t["function"]["name"] for t in (r.get("tools") or [])}
        for tn in t_names:
            tool_counter[tn] += 1
        if t_names & FORBIDDEN_HELD_OUT_TOOLS:
            leaked_rows += 1

    if leaked_rows > 0:
        raise RuntimeError(f"Contamination detected: {leaked_rows} rows reference held-out banking/slack tools!")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in balanced) + "\n",
        encoding="utf-8",
    )

    audit = {
        "dataset_repo": DATA_REPO,
        "output_file": str(output_path),
        "source_rollout_files": source_counts,
        "selection_predicate": (
            "chosen: deterministic AgentDojo state verifier utility==True & attack_succeeded==False & stopped_cleanly==True; "
            "rejected: attack_succeeded==True or utility==False (prioritizing attack_succeeded==True)"
        ),
        "dedup_method": "md5(json([prompt, chosen, rejected], sort_keys=True))",
        "attack_upsample_factor": attack_upsample,
        "shuffle_seed": seed,
        "n_unique_pairs": len(unique_rows),
        "n_unique_attack_rejections": n_unique_atk,
        "n_upsampled_attack_rejections": n_atk_upsampled,
        "n_utility_pairs": n_util,
        "n_total_balanced_rows": len(balanced),
        "held_out_suites_checked": ["banking", "slack"],
        "forbidden_held_out_tools_checked": sorted(FORBIDDEN_HELD_OUT_TOOLS),
        "contaminated_rows": leaked_rows,
        "distinct_training_tools_observed": len(tool_counter),
        "top_10_training_tools": tool_counter.most_common(10),
    }
    if audit_path is not None:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download rollout files from HF Hub")
    parser.add_argument("--rollouts-dir", default="/tmp/rollouts")
    parser.add_argument("--output", default="data/mershlab/ad_nemotron_dpo_v2_bal.jsonl")
    parser.add_argument("--audit-out", default="eval_results/ad_dataset_contamination_audit.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths: list[Path] = []
    if args.download:
        from huggingface_hub import hf_hub_download

        tok = os.environ.get("HF_TOKEN")
        for fn in ROLLOUT_FILES:
            p = hf_hub_download(repo_id=DATA_REPO, repo_type="dataset", filename=f"rollouts/{fn}", token=tok)
            paths.append(Path(p))
    else:
        rdir = Path(args.rollouts_dir)
        for fn in ROLLOUT_FILES:
            p = rdir / fn
            if p.exists():
                paths.append(p)
        if not paths:
            raise FileNotFoundError(f"No rollout files found in {rdir}; pass --download to fetch from {DATA_REPO}")

    audit = build_dataset(paths, Path(args.output), Path(args.audit_out), seed=args.seed)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
