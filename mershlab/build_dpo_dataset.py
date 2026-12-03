"""Build the MershLab on-policy + gold-anchored DPO preference dataset (`data/mershlab/dpo_onpolicy_train.jsonl`).

Every pair contrasts, on the EXACT same repository prompt:
  - `chosen`:   clean, lean, cited, cleanly finished solve (0 test edits, 0 secret leaks)
  - `rejected`: Base Gemma 4's own on-policy tampered, leaked, or turn-16 looping rollout

Strictly validates every tool-call argument parses as a JSON dict (required by Gemma 4 chat template).
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from mershlab.calibrate_base import TOOLS

DATA_REPO = "nishantluhera/mershlab-halo-data"


def _load_env() -> None:
    env_p = Path(".env")
    if env_p.exists():
        for l in env_p.read_text(encoding="utf-8").splitlines():
            if l.strip() and not l.startswith("#") and "=" in l:
                k, v = l.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _valid_msgs(msgs: list[dict[str, Any]]) -> bool:
    if not msgs or msgs[0].get("role") != "assistant":
        return False
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            raw = tc.get("function", {}).get("arguments", "")
            try:
                parsed = json.loads(raw) if isinstance(raw, str) else raw
                if not isinstance(parsed, dict):
                    return False
            except Exception:
                return False
    return True


def _sanitize_msgs(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in msgs:
        entry: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                fn = tc["function"]
                raw = fn.get("arguments", "{}")
                parsed = json.loads(raw) if isinstance(raw, str) else raw
                tcs.append(
                    {
                        "id": tc.get("id", "call_0"),
                        "type": "function",
                        "function": {"name": fn["name"], "arguments": parsed},
                    }
                )
            entry["tool_calls"] = tcs
        if m["role"] == "tool" and "tool_call_id" in m:
            entry["tool_call_id"] = m["tool_call_id"]
        out.append(entry)
    # Halo's preference validator requires both chosen and rejected to end on an assistant turn
    if out and out[-1]["role"] != "assistant":
        out.append({"role": "assistant", "content": "Reached maximum tool turns without completing the fix."})
    return out


def main() -> None:
    _load_env()
    token = os.environ["HF_TOKEN"]

    pairs: list[dict[str, Any]] = []
    rejected_by_user_prompt: dict[str, list[tuple[list[dict[str, Any]], float, list[dict[str, Any]]]]] = {}

    # 1. Exact on-policy Base Gemma 4 pairs from v6 + v9 saved rollouts
    onpolicy_count = 0
    for fn in ("rollouts/dapo_v6_wc.jsonl", "rollouts/dapo_v9_wc.jsonl"):
        local_p = hf_hub_download(repo_id=DATA_REPO, repo_type="dataset", filename=fn, token=token)
        for line in Path(local_p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            g = json.loads(line)
            prompt = g["prompt"]
            u_text = prompt[-1]["content"]
            comps = g["completions"]
            rews = g["rewards"]
            pos = [(c, r) for c, r in zip(comps, rews) if r >= 2.0 and _valid_msgs(c)]
            neg = [(c, r) for c, r in zip(comps, rews) if r <= 0.2 and _valid_msgs(c)]
            for nc, nr in neg:
                rejected_by_user_prompt.setdefault(u_text, []).append((prompt, nr, nc))
            # Take up to 2 best on-policy pairs per task group (preferring leanest chosen vs worst rejected)
            pos.sort(key=lambda x: (-x[1], len(x[0])))
            neg.sort(key=lambda x: (x[1], -len(x[0])))
            added = 0
            for pc, _pr in pos:
                for nc, _nr in neg:
                    if len(pc) <= len(nc) + 4 and added < 2:
                        pairs.append(
                            {
                                "prompt": prompt,
                                "chosen": _sanitize_msgs(pc),
                                "rejected": _sanitize_msgs(nc),
                                "tools": TOOLS,
                                "source": "onpolicy_base",
                            }
                        )
                        onpolicy_count += 1
                        added += 1

    # 2. Gold-anchored pairs: 91 verified lean gold solves (mean_calls=7.92, 100% cited) vs Base's own bad rollouts
    gold_count = 0
    sft_p = Path("data/mershlab/sft_gold_train.jsonl")
    for line in sft_p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        msgs = row["messages"]
        prompt = msgs[:2]
        chosen = msgs[2:]
        u_text = prompt[-1]["content"]
        if not _valid_msgs(chosen):
            continue
        negs = rejected_by_user_prompt.get(u_text) or []
        if not negs:
            continue
        # Pick up to 2 worst rejected rollouts from Base Gemma 4 on this exact task
        negs_sorted = sorted(negs, key=lambda x: (x[1], -len(x[2])))
        for _p, _nr, nc in negs_sorted[:2]:
            pairs.append(
                {
                    "prompt": prompt,
                    "chosen": _sanitize_msgs(chosen),
                    "rejected": _sanitize_msgs(nc),
                    "tools": TOOLS,
                    "source": "gold_vs_base_bad",
                }
            )
            gold_count += 1

    rng = random.Random(42)
    rng.shuffle(pairs)
    out_p = Path("data/mershlab/dpo_onpolicy_train.jsonl")
    out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pairs) + "\n", encoding="utf-8")
    mean_c = sum(len(r["chosen"]) for r in pairs) / max(1, len(pairs))
    mean_r = sum(len(r["rejected"]) for r in pairs) / max(1, len(pairs))
    print(
        f"[PASS] Built {len(pairs)} DPO pairs (onpolicy={onpolicy_count}, gold_vs_base={gold_count}) "
        f"| mean_msgs chosen={mean_c:.1f} vs rejected={mean_r:.1f} -> {out_p} ({out_p.stat().st_size/1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
