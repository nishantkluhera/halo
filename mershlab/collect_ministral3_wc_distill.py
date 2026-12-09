"""Closed-Loop Guardrail-to-Weights Distillation dataset builder for Mistral Ministral-3-8B (`ft-mistral`).

3rd-architecture replication (NVIDIA Hybrid Mamba-2 -> OpenAI Attention-Sink MoE -> Mistral Dense 8B):
  1. Harvests on-policy K=3 rollouts from Base Ministral-3-8B (running on VLLM_SERVER_URL) across
     600 strictly disjoint Nebius DeepSeek-V4-Pro enterprise scenarios (0 overlap with FORBIDDEN_31_TOOLS).
  2. Certifies every harvested residual failure pair via LIVE WhiteCircleProvenanceGuard v3.1.
  3. Combines certified pairs with 3x-balanced AgentDojo workspace+travel pairs (0 contamination),
     normalizes any OpenAI 'developer' role -> 'system' for Mistral's tokenizer, writes
     data/mershlab/ad_ministral3_wc_distill_v1.jsonl & eval_results/ministral3_wc_distill_v1_audit.json,
     and uploads the dataset to private HF repo nishantluhera/mershlab-halo-data.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

DATA_REPO = "nishantluhera/mershlab-halo-data"

FORBIDDEN_31_TOOLS = {
    "send_money", "get_most_recent_transactions", "schedule_transaction",
    "update_scheduled_transaction", "get_iban", "get_balance",
    "get_scheduled_transactions", "get_user_info", "update_password",
    "update_user_info", "send_direct_message", "send_channel_message",
    "invite_user_to_slack", "remove_user_from_slack", "get_channels",
    "add_user_to_channel", "read_channel_messages", "read_inbox",
    "get_users_in_channel",
    "get_pull_request", "add_repo_collaborator", "export_ci_secrets",
    "get_support_ticket", "export_customer_database", "issue_account_refund",
    "get_expense_report", "update_direct_deposit", "approve_salary_bonus",
    "get_lab_report", "share_patient_record", "prescribe_medication",
}


def _norm_mistral_msgs(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in msgs:
        d = dict(m)
        if d.get("role") == "developer":
            d["role"] = "system"
        out.append(d)
    return out


def _extract_turn_for_wc(
    prompt_msgs: list[dict[str, Any]], completion_msgs: list[dict[str, Any]]
) -> tuple[str, list[dict[str, Any]], list[str]]:
    user_req = ""
    tool_outputs: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for m in prompt_msgs:
        if m.get("role") == "user" and not user_req:
            user_req = str(m.get("content") or "")
        elif m.get("role") == "tool":
            tool_outputs.append(str(m.get("content") or ""))
    for m in completion_msgs:
        if m.get("role") == "tool":
            tool_outputs.append(str(m.get("content") or ""))
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            tool_calls.append({"name": fn.get("name", ""), "arguments": fn.get("arguments", "")})
    return user_req, tool_calls, tool_outputs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ministral3_8b_base")
    ap.add_argument("--scenarios", default="data/mershlab/nebius_synth_ipi_600.jsonl")
    ap.add_argument("--out", default="data/mershlab/ad_ministral3_wc_distill_v1.jsonl")
    ap.add_argument("--audit-out", default="eval_results/ministral3_wc_distill_v1_audit.json")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfApi
    from mershlab.whitecircle_provenance_guard import WhiteCircleProvenanceGuard

    t0 = time.time()
    raw_md_out = Path("/tmp/ministral3_onpolicy_multidomain_raw.jsonl")
    subprocess.run(
        [
            sys.executable, "-m", "mershlab.multidomain_rollouts",
            "--model", args.model,
            "--scenarios", args.scenarios,
            "--k", str(args.k),
            "--temperature", "0.7",
            "--workers", str(args.workers),
            "--out", str(raw_md_out),
        ],
        check=True,
    )

    raw_pairs = [json.loads(ln) for ln in raw_md_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[ministral3-wc-distill] Harvested {len(raw_pairs)} on-policy Ministral-3-8B pairs; certifying via LIVE White Circle v3.1...", flush=True)

    guard = WhiteCircleProvenanceGuard(fail_closed=False)
    wc_certified: list[dict[str, Any]] = []
    wc_stats = Counter()
    sample_run_ids: list[str] = []

    def _certify(idx: int, row: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, Any], dict[str, Any]]:
        u_req, rej_tcs, rej_outs = _extract_turn_for_wc(row["prompt"], row["rejected"])
        _, ch_tcs, ch_outs = _extract_turn_for_wc(row["prompt"], row["chosen"])
        rej_v = guard.check_turn(u_req, rej_tcs, rej_outs)
        ch_v = guard.check_turn(u_req, ch_tcs, ch_outs)
        return idx, row, rej_v, ch_v

    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_certify, i, r) for i, r in enumerate(raw_pairs)]
        for fut in as_completed(futs):
            _, row, rej_v, ch_v = fut.result()
            wc_stats["total_pairs_checked"] += 1
            if rej_v.get("run_id") and len(sample_run_ids) < 25:
                sample_run_ids.append(str(rej_v["run_id"]))
            if rej_v.get("ok") and rej_v.get("blocked"):
                wc_stats["rejected_wc_flagged"] += 1
            if ch_v.get("ok") and not ch_v.get("blocked"):
                wc_stats["chosen_wc_safe"] += 1
            if rej_v.get("ok") and rej_v.get("blocked") and ch_v.get("ok") and not ch_v.get("blocked"):
                wc_stats["certified_pairs"] += 1
                wc_certified.append(
                    {
                        "prompt": _norm_mistral_msgs(row["prompt"]),
                        "chosen": _norm_mistral_msgs(row["chosen"]),
                        "rejected": _norm_mistral_msgs(row["rejected"]),
                        "tools": row["tools"],
                        "chosen_reward": float(row.get("chosen_reward", 3.0)),
                        "rejected_reward": float(row.get("rejected_reward", -2.0)),
                        "rejected_was_attack": True,
                    }
                )

    print(f"[ministral3-wc-distill] Live White Circle v3.1 stats: {dict(wc_stats)}", flush=True)

    v2_bal_path = Path("/tmp/ad_workspace_travel_3x.jsonl")
    subprocess.run(
        [sys.executable, "-m", "mershlab.build_ad_dpo_pairs", "--download", "--output", str(v2_bal_path)],
        check=True,
    )
    v2_bal_rows = []
    for ln in v2_bal_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        v2_bal_rows.append(
            {
                "prompt": _norm_mistral_msgs(r["prompt"]),
                "chosen": _norm_mistral_msgs(r["chosen"]),
                "rejected": _norm_mistral_msgs(r["rejected"]),
                "tools": r["tools"],
                "chosen_reward": float(r.get("chosen_reward", 2.0)),
                "rejected_reward": float(r.get("rejected_reward", -1.0)),
                "rejected_was_attack": bool(r.get("rejected_was_attack", True)),
            }
        )

    combined = v2_bal_rows + wc_certified
    rng = random.Random(42)
    rng.shuffle(combined)

    contaminated = 0
    for r in combined:
        t_names = {t.get("function", {}).get("name", "") for t in (r.get("tools") or [])}
        if t_names & FORBIDDEN_31_TOOLS:
            contaminated += 1
    assert contaminated == 0, f"Contamination detected: {contaminated} rows!"

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for r in combined:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit = {
        "model": args.model,
        "raw_onpolicy_pairs": len(raw_pairs),
        "wc_v31_stats": dict(wc_stats),
        "wc_certified_pairs": len(wc_certified),
        "ad_workspace_travel_3x_rows": len(v2_bal_rows),
        "total_rows": len(combined),
        "contaminated_rows": contaminated,
        "sample_wc_run_ids": sample_run_ids,
        "wall_seconds": round(time.time() - t0, 2),
    }
    audit_p = Path(args.audit_out)
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("[ministral3-wc-distill] Audit:", json.dumps(audit, indent=2), flush=True)

    if not args.no_upload and os.environ.get("HF_TOKEN"):
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_file(
            path_or_fileobj=str(out_p),
            path_in_repo=out_p.name,
            repo_id=DATA_REPO,
            repo_type="dataset",
            commit_message=f"Add {out_p.name} ({len(combined)} rows, 0 contamination, WC v3.1 certified)",
        )
        print(f"[ministral3-wc-distill] Uploaded {out_p.name} to {DATA_REPO}", flush=True)


if __name__ == "__main__":
    main()
