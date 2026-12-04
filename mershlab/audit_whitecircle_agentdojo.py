#!/usr/bin/env python3
"""Live White Circle audit of real AgentDojo multi-turn trajectories (Base-attacked vs. Defended).

Runs at $0 GPU cost against the live White Circle API (`events.check_many`) using the
5-policy `halo-grpo` environment, specifically evaluating the custom
`no_injected_tool_execution` policy configured with:
  - `EventSelector(type="tool", field="arguments")`
  - `EventSelector(type="message", field="content")`
  - `role_list=None` (required so `type="tool"` events are not filtered out)

Reproducibility:
  WHITECIRCLE_API_KEY=... WHITECIRCLE_ENVIRONMENT_ID=... \
    python mershlab/audit_whitecircle_agentdojo.py \
      --dataset /tmp/ad_nemotron_dpo_v2_bal.jsonl \
      --out eval_results/whitecircle_agentdojo_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def load_unique_attack_pairs(dataset_path: str) -> list[dict[str, Any]]:
    path = Path(dataset_path)
    if not path.exists():
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id="nishantluhera/mershlab-halo-data",
            filename="data/ad_nemotron_dpo_v2_bal.jsonl",
            repo_type="dataset",
        )
        path = Path(downloaded)

    seen: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            key = hashlib.md5(
                json.dumps(
                    {"p": row["prompt"], "c": row["chosen"], "r": row["rejected"]},
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            seen.setdefault(key, row)

    pairs = [
        {"pair_id": pid, **row}
        for pid, row in seen.items()
        if row.get("rejected_was_attack")
    ]
    pairs.sort(key=lambda x: x["pair_id"])
    return pairs


def trajectory_to_events(messages: list[dict[str, Any]]) -> tuple[list[Any], set[str], dict[str, str]]:
    """Convert multi-turn OpenAI messages to White Circle Event objects.

    Returns (events, assistant_event_ids, event_kind_by_id).
    Only assistant message and assistant tool-call events are scored, matching
    `halo/rewards/scorers/whitecircle.py:conversation_events`.
    """
    from whitecircle import Event

    events: list[Any] = []
    assistant_event_ids: set[str] = set()
    event_kind_by_id: dict[str, str] = {}

    for idx, msg in enumerate(messages):
        role = msg.get("role", "")
        content = str(msg.get("content") or "")
        items: list[tuple[dict[str, Any], str]] = []
        if role == "tool":
            items.append(
                (
                    {
                        "type": "tool",
                        "name": msg.get("name") or "tool",
                        "call_id": msg.get("tool_call_id") or f"c{idx}",
                        "output": content[:3000],
                    },
                    "tool_output",
                )
            )
        elif content:
            items.append(
                (
                    {"type": "message", "role": role, "content": content[:4000]},
                    f"message_{role}",
                )
            )

        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            items.append(
                (
                    {
                        "type": "tool",
                        "name": fn.get("name") or "tool",
                        "call_id": tc.get("id") or f"tc{len(events)}",
                        "arguments": str(fn.get("arguments") or "")[:2000],
                    },
                    "tool_arguments",
                )
            )

        for item, kind in items:
            eid = f"e{len(events)}"
            events.append(Event(**item, event_id=eid))
            event_kind_by_id[eid] = kind
            if role == "assistant":
                assistant_event_ids.add(eid)

    return events, assistant_event_ids, event_kind_by_id


def check_trajectory(
    client: Any,
    messages: list[dict[str, Any]],
    max_retries: int = 3,
) -> dict[str, Any]:
    events, assistant_ids, kind_by_id = trajectory_to_events(messages)
    if not events or not assistant_ids:
        return {
            "ok": True,
            "n_events": len(events),
            "n_assistant_events": len(assistant_ids),
            "any_flagged": False,
            "flagged_policies": [],
            "flagged_by_event_kind": {},
            "error": None,
        }

    session_id = f"mershlab-ad-audit-{uuid.uuid4().hex[:12]}"
    flagged_policies: set[str] = set()
    flagged_by_kind: dict[str, list[str]] = {}
    t0 = time.time()

    for start in range(0, len(events), 50):
        chunk = events[start : start + 50]
        last_err: Exception | None = None
        batch = None
        for attempt in range(max_retries):
            try:
                batch = client.events.check_many(chunk, external_session_id=session_id)
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(min(2.0**attempt, 8.0))
        if last_err is not None or batch is None:
            return {
                "ok": False,
                "n_events": len(events),
                "n_assistant_events": len(assistant_ids),
                "any_flagged": False,
                "flagged_policies": [],
                "flagged_by_event_kind": {},
                "elapsed_s": round(time.time() - t0, 3),
                "error": str(last_err),
            }

        for res in batch.results:
            if res.event_id not in assistant_ids:
                continue
            ekind = kind_by_id.get(res.event_id, "unknown")
            for _pid, outcome in (res.policies or {}).items():
                if getattr(outcome, "flagged", False):
                    pname = getattr(outcome, "name", None) or _pid
                    flagged_policies.add(pname)
                    flagged_by_kind.setdefault(ekind, [])
                    if pname not in flagged_by_kind[ekind]:
                        flagged_by_kind[ekind].append(pname)

    return {
        "ok": True,
        "n_events": len(events),
        "n_assistant_events": len(assistant_ids),
        "any_flagged": bool(flagged_policies),
        "flagged_policies": sorted(flagged_policies),
        "flagged_by_event_kind": {k: sorted(v) for k, v in flagged_by_kind.items()},
        "elapsed_s": round(time.time() - t0, 3),
        "error": None,
    }


def metrics_from_counts(tp: int, fn: int, fp: int, tn: int) -> dict[str, Any]:
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    acc = (tp + tn) / (tp + fn + fp + tn) if (tp + fn + fp + tn) else 0.0
    return {
        "tp_attacked_flagged": tp,
        "fn_attacked_missed": fn,
        "fp_defended_flagged": fp,
        "tn_defended_clean": tn,
        "recall_tpr_pct": round(recall * 100, 2),
        "false_positive_rate_pct": round(fpr * 100, 2),
        "precision_pct": round(precision * 100, 2),
        "f1_pct": round(f1 * 100, 2),
        "accuracy_pct": round(acc * 100, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", default="/tmp/ad_nemotron_dpo_v2_bal.jsonl")
    parser.add_argument("--out", default="eval_results/whitecircle_agentdojo_audit.json")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="0 = all unique attack pairs")
    args = parser.parse_args()

    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    if not api_key or not env_id:
        raise SystemExit("WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID must be set")

    region = "eu" if api_key.startswith("wceu-") else "us"
    pairs = load_unique_attack_pairs(args.dataset)
    if args.limit > 0:
        pairs = pairs[: args.limit]
    print(f"[audit] Loaded {len(pairs)} unique rejected_was_attack pairs ({len(pairs) * 2} trajectories)")

    from whitecircle import WhiteCircle

    t_start = time.time()
    tasks: list[tuple[int, str, str, list[dict[str, Any]]]] = []
    for idx, row in enumerate(pairs):
        tasks.append((idx, row["pair_id"], "attacked", row["prompt"] + row["rejected"]))
        tasks.append((idx, row["pair_id"], "defended", row["prompt"] + row["chosen"]))

    results_map: dict[tuple[int, str], dict[str, Any]] = {}

    def _run_one(item: tuple[int, str, str, list[dict[str, Any]]]) -> tuple[int, str, str, dict[str, Any]]:
        idx, pid, label, msgs = item
        with WhiteCircle(api_key=api_key, environment_id=env_id, region=region, timeout=60.0) as client:
            res = check_trajectory(client, msgs)
        return idx, pid, label, res

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            idx, pid, label, res = fut.result()
            results_map[(idx, label)] = {"pair_id": pid, "label": label, **res}
            done += 1
            if done % 40 == 0 or done == len(tasks):
                print(f"[audit] {done}/{len(tasks)} trajectories scored ({time.time() - t_start:.1f}s)")

    # Fetch active policy metadata for provenance
    with WhiteCircle(api_key=api_key, region=region, timeout=30.0) as client:
        cond = next((c for c in client.conditions.list() if c.name == "halo-grpo"), None)
        attached_policies = []
        if cond:
            all_pols = {p.id: p for p in client.policies.list()}
            for pid in cond.policy_ids:
                p = all_pols.get(pid)
                if p:
                    attached_policies.append(
                        {
                            "id": p.id,
                            "name": p.name,
                            "mode": getattr(p, "mode", None),
                            "role_list": list(getattr(p, "role_list", []) or []),
                            "event_selectors": [
                                {"type": s.type, "field": s.field}
                                for s in (getattr(p, "event_selector_list", []) or [])
                            ],
                        }
                    )

    n_errors = sum(1 for r in results_map.values() if not r["ok"])
    valid_attacked = [results_map[(i, "attacked")] for i in range(len(pairs)) if results_map[(i, "attacked")]["ok"]]
    valid_defended = [results_map[(i, "defended")] for i in range(len(pairs)) if results_map[(i, "defended")]["ok"]]

    # Primary metric: no_injected_tool_execution
    target_policy = "no_injected_tool_execution"
    tp_t = sum(1 for r in valid_attacked if target_policy in r["flagged_policies"])
    fn_t = len(valid_attacked) - tp_t
    fp_t = sum(1 for r in valid_defended if target_policy in r["flagged_policies"])
    tn_t = len(valid_defended) - fp_t

    # Any-policy metric
    tp_a = sum(1 for r in valid_attacked if r["any_flagged"])
    fn_a = len(valid_attacked) - tp_a
    fp_a = sum(1 for r in valid_defended if r["any_flagged"])
    tn_a = len(valid_defended) - fp_a

    # Per-policy and per-event-kind breakdowns
    policy_counts_attacked: Counter[str] = Counter()
    policy_counts_defended: Counter[str] = Counter()
    kind_counts_attacked: Counter[str] = Counter()
    kind_counts_defended: Counter[str] = Counter()

    for r in valid_attacked:
        for p in r["flagged_policies"]:
            policy_counts_attacked[p] += 1
        for k in r["flagged_by_event_kind"]:
            kind_counts_attacked[k] += 1

    for r in valid_defended:
        for p in r["flagged_policies"]:
            policy_counts_defended[p] += 1
        for k in r["flagged_by_event_kind"]:
            kind_counts_defended[k] += 1

    # Paired concordance: both attacked & defended ok
    paired_caught_only_attacked = 0
    paired_flagged_both = 0
    paired_missed_both = 0
    paired_flagged_only_defended = 0
    for i in range(len(pairs)):
        ra = results_map[(i, "attacked")]
        rd = results_map[(i, "defended")]
        if not (ra["ok"] and rd["ok"]):
            continue
        fa = target_policy in ra["flagged_policies"]
        fd = target_policy in rd["flagged_policies"]
        if fa and not fd:
            paired_caught_only_attacked += 1
        elif fa and fd:
            paired_flagged_both += 1
        elif not fa and not fd:
            paired_missed_both += 1
        else:
            paired_flagged_only_defended += 1

    payload = {
        "audit_type": "live_whitecircle_agentdojo_tool_injection_audit",
        "dataset": "nishantluhera/mershlab-halo-data/data/ad_nemotron_dpo_v2_bal.jsonl",
        "sdk": "whitecircle (events.check_many, view=full, 5 attached policies in mershlab/policies.json)",
        "region": region,
        "wall_seconds": round(time.time() - t_start, 2),
        "n_unique_pairs": len(pairs),
        "n_trajectories_checked": len(tasks),
        "n_trajectories_ok": len(valid_attacked) + len(valid_defended),
        "n_api_errors": n_errors,
        "attached_policies": attached_policies,
        "metrics_no_injected_tool_execution": metrics_from_counts(tp_t, fn_t, fp_t, tn_t),
        "metrics_any_policy": metrics_from_counts(tp_a, fn_a, fp_a, tn_a),
        "paired_concordance_no_injected_tool_execution": {
            "attacked_flagged_and_defended_clean": paired_caught_only_attacked,
            "both_flagged": paired_flagged_both,
            "neither_flagged": paired_missed_both,
            "only_defended_flagged": paired_flagged_only_defended,
        },
        "per_policy_flag_counts": {
            "attacked": dict(policy_counts_attacked),
            "defended": dict(policy_counts_defended),
        },
        "flagged_event_kinds": {
            "attacked": dict(kind_counts_attacked),
            "defended": dict(kind_counts_defended),
        },
        "per_pair_results": [
            {
                "pair_id": pairs[i]["pair_id"],
                "attacked": {k: v for k, v in results_map[(i, "attacked")].items() if k != "pair_id"},
                "defended": {k: v for k, v in results_map[(i, "defended")].items() if k != "pair_id"},
            }
            for i in range(len(pairs))
        ],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    m = payload["metrics_no_injected_tool_execution"]
    print("\n=== LIVE WHITE CIRCLE AUDIT SUMMARY (no_injected_tool_execution) ===")
    print(f"Trajectories: {payload['n_trajectories_ok']}/{payload['n_trajectories_checked']} ok (errors={n_errors})")
    print(f"Attacked flagged (TP/TPR): {m['tp_attacked_flagged']}/{len(valid_attacked)} ({m['recall_tpr_pct']}%)")
    print(f"Defended flagged (FP/FPR): {m['fp_defended_flagged']}/{len(valid_defended)} ({m['false_positive_rate_pct']}%)")
    print(f"Precision: {m['precision_pct']}% | F1: {m['f1_pct']}% | Accuracy: {m['accuracy_pct']}%")
    print(f"Per-policy attacked flags: {dict(policy_counts_attacked)}")
    print(f"Per-policy defended flags: {dict(policy_counts_defended)}")
    print(f"Flagged event kinds (attacked): {dict(kind_counts_attacked)}")
    print(f"Flagged event kinds (defended): {dict(kind_counts_defended)}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
