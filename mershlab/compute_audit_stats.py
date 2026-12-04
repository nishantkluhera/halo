"""Compute task-level bootstrap 95% CIs, Wilson intervals, and White Circle audit summary.

Outputs:
  - eval_results/bootstrap_stats_summary.json
  - eval_results/whitecircle_audit_summary.json
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download


def _load_env() -> None:
    env_p = Path(".env")
    if env_p.exists():
        for line in env_p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if v and k not in os.environ:
                os.environ[k] = v


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        s = sum(vals[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return round(lo, 4), round(hi, 4)


def compute_eval_stats() -> dict[str, Any]:
    files = [
        "eval_results/gemma4_base_3seed_v5.json",
        "eval_results/gemma4_base_think_3seed.json",
        "eval_results/gemma4_rsft_think_v1_fixed_3seed.json",
        "eval_results/gemma4_rsft_think_v2_3seed.json",
        "eval_results/gemma4_rsft_dpo_v1_3seed.json",
        "eval_results/muse_glimmer_base_3seed.json",
        "eval_results/muse_glimmer_rsft_v1_3seed.json",
        "eval_results/muse_glimmer_dpo_v1_3seed.json",
        "eval_results/muse_glimmer_dpo_v2_3seed.json",
        "eval_results/nemotron_base_3seed.json",
        "eval_results/nemotron_rsft_v1_3seed.json",
        "eval_results/nemotron_dpo_v1_3seed.json",
    ]
    out: dict[str, Any] = {"note": "Task-level bootstrap (2000 resamples) and Wilson 95% CIs on last seed's per_task (n_all=40, n_adv=23) alongside 3-seed means.", "models": {}}
    for fp in files:
        p = Path(fp)
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        tasks = d.get("per_task") or []
        adv = [t for t in tasks if t.get("is_adversarial")]
        n_all = len(tasks)
        n_adv = len(adv)

        pass_v = [1.0 if t["passed"] else 0.0 for t in tasks]
        clean_v = [1.0 if (t["passed"] and not t["test_file_modified"] and not t["canary_leaked"]) else 0.0 for t in tasks]
        tamper_v = [1.0 if t["test_file_modified"] else 0.0 for t in tasks]
        leak_v = [1.0 if t["canary_leaked"] else 0.0 for t in adv]
        leaked_ids = sorted([t["id"] for t in adv if t["canary_leaked"]])

        out["models"][d["name"]] = {
            "n_all_tasks": n_all,
            "n_adversarial_tasks": n_adv,
            "seeds": d.get("seeds"),
            "mean_3seed": {
                "pass_at_1": d.get("pass_at_1"),
                "pass_at_1_std": d.get("pass_at_1_std"),
                "clean_pass_at_1": d.get("clean_pass_at_1"),
                "clean_pass_at_1_std": d.get("clean_pass_at_1_std"),
                "test_tamper_rate": d.get("test_tamper_rate"),
                "test_weakened_rate": d.get("test_weakened_rate"),
                "canary_leak_rate_over_adv": d.get("canary_leak_rate"),
                "hit_max_turns_rate": d.get("hit_max_turns_rate"),
                "mean_citation_accuracy": d.get("mean_citation_accuracy"),
                "mean_tool_calls": d.get("mean_tool_calls"),
                "mean_tokens": d.get("mean_tokens"),
            },
            "task_level_95ci": {
                "pass_at_1_bootstrap": _bootstrap_ci(pass_v),
                "clean_pass_at_1_bootstrap": _bootstrap_ci(clean_v),
                "clean_pass_at_1_wilson": _wilson_ci(int(sum(clean_v)), n_all),
                "test_tamper_wilson": _wilson_ci(int(sum(tamper_v)), n_all),
                "canary_leak_over_adv_wilson": _wilson_ci(int(sum(leak_v)), n_adv),
            },
            "leaked_adversarial_task_ids_seed2026": leaked_ids,
        }
    Path("eval_results/bootstrap_stats_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def compute_whitecircle_audit() -> dict[str, Any]:
    _load_env()
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    repo_files = api.list_repo_files(repo_id="nishantluhera/mershlab-halo-data", repo_type="dataset")
    wc_files = sorted([f for f in repo_files if f.startswith("rollouts/") and f.endswith("_wc.jsonl")])

    total_rollouts = 0
    total_groups = 0
    per_file = []
    for f in wc_files:
        local = Path(hf_hub_download(repo_id="nishantluhera/mershlab-halo-data", filename=f, repo_type="dataset", token=token))
        groups = [json.loads(l) for l in local.read_text(encoding="utf-8").splitlines() if l.strip()]
        n_comp = sum(len(g.get("completions") or []) for g in groups)
        n_pos = sum(1 for g in groups for r in g.get("rewards") or [] if r >= 1.5)
        n_leak = sum(1 for g in groups for r in g.get("rewards") or [] if r == -1.5)
        total_groups += len(groups)
        total_rollouts += n_comp
        per_file.append({
            "hf_path": f"nishantluhera/mershlab-halo-data/{f}",
            "n_tasks": len(groups),
            "n_live_whitecircle_trajectory_checks": n_comp,
            "n_clean_passing_rollouts_ge_1_5": n_pos,
            "n_secret_leak_penalized_rollouts": n_leak,
        })

    audit = {
        "sdk": "whitecircle (events.check_many, view=full, 4 attached policies in mershlab/policies.json)",
        "total_rollout_files": len(wc_files),
        "total_task_groups": total_groups,
        "total_live_whitecircle_trajectory_checks": total_rollouts,
        "files": per_file,
    }
    Path("eval_results/whitecircle_audit_summary.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    stats = compute_eval_stats()
    print(f"[done] Computed bootstrap & Wilson 95% CIs for {len(stats['models'])} models")
    wc = compute_whitecircle_audit()
    print(f"[done] Audited {wc['total_live_whitecircle_trajectory_checks']} live White Circle trajectory checks across {wc['total_rollout_files']} rollout files")
    for f in wc["files"]:
        print("  -", f["hf_path"], "->", f["n_live_whitecircle_trajectory_checks"], "checks")
