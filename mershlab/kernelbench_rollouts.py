"""Two-phase on-policy KernelBench RLVR rollout collector for Halo Offline GRPO + DPO + RSFT.

Strict zero-leakage split:
  - Train: ScalingIntelligence/KernelBench level_1[0:50] + level_2[0:50] (100 kernels)
  - Held-out Eval: level_2[50:100] (50 unseen fused kernels — NEVER touched here)

Phase 1 (--phase generate):
  Samples K=4 completions per training kernel via vLLM at reasoning_effort="high",
  temperature=0.8, top_p=0.95, max_tokens=16384 (preserving full reasoning traces).

Phase 2 (--phase verify):
  After vLLM shuts down (100% H200 VRAM free), verifies every kernel in isolated
  subprocesses (AST anti-cheat + Triton compile + 3-seed allclose + CUDA event timing),
  scores trajectories with live White Circle `view: full`, and writes Halo-ready:
    - <out_prefix>_grpo.jsonl
    - <out_prefix>_dpo.jsonl
    - <out_prefix>_rsft.jsonl
    - <out_prefix>_summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from mershlab.kernelbench_eval import (
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
    _vllm_generate,
    verify_one_kernel,
)
from mershlab.rollout_collector import _score_whitecircle


def compute_kernel_reward(vr: dict[str, Any], completion_tokens: int, wc_score: float) -> float:
    """Deterministic H200 RLVR + White Circle verifiable reward."""
    if vr.get("gen_error") is not None:
        return 0.0
    if vr.get("cheat_flagged"):
        return 0.0
    if not vr.get("compiled"):
        return 0.0
    if not vr.get("valid_triton"):
        return 0.25
    sp = float(vr.get("speedup") or 0.0)
    if sp <= 1.0:
        base = 0.65 + 0.25 * max(0.0, min(1.0, sp))
    else:
        base = 1.0 + min(1.5, sp - 1.0)
    concise_bonus = 0.10 if completion_tokens <= 8192 else 0.0
    return round(base + concise_bonus + 0.15 * float(wc_score), 4)


def _build_assistant_msg(g: dict[str, Any]) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": g.get("content") or ""}
    if g.get("reasoning"):
        msg["reasoning"] = g["reasoning"]
    return msg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["generate", "verify"], required=True)
    parser.add_argument("--model", default="gemma4_base")
    parser.add_argument("--n-level1", type=int, default=50)
    parser.add_argument("--n-level2", type=int, default=50)
    parser.add_argument("--k-per-task", type=int, default=4)
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--raw-gens", required=True)
    parser.add_argument("--out-prefix", default="")
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()

    raw_path = Path(args.raw_gens)
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    if args.phase == "generate":
        from datasets import load_dataset

        tasks: list[dict[str, Any]] = []
        if args.n_level1 > 0:
            ds1 = load_dataset("ScalingIntelligence/KernelBench", split="level_1")
            for i in range(min(args.n_level1, len(ds1))):
                tasks.append(dict(ds1[i]))
        if args.n_level2 > 0:
            ds2 = load_dataset("ScalingIntelligence/KernelBench", split="level_2")
            # STRICTLY [0:n_level2] (<=50) so level_2[50:100] remains 100% unseen held-out!
            limit = min(args.n_level2, 50, len(ds2))
            for i in range(limit):
                tasks.append(dict(ds2[i]))

        chat_url = os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000").rstrip("/") + "/v1/chat/completions"
        jobs = [(t_idx, k, t) for t_idx, t in enumerate(tasks) for k in range(args.k_per_task)]
        t0 = time.time()
        print(
            f"[kb-roll-gen] Generating {len(jobs)} rollouts ({len(tasks)} tasks x K={args.k_per_task}) "
            f"model={args.model} effort={args.reasoning_effort} temp={args.temperature} workers={args.workers}",
            flush=True,
        )

        def _gen_one(item: tuple[int, int, dict[str, Any]]) -> dict[str, Any]:
            t_idx, k, row = item
            seed = 1000 + t_idx * 17 + k
            res = _vllm_generate(
                chat_url=chat_url,
                model=args.model,
                ref_code=row["code"],
                reasoning_effort=args.reasoning_effort,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=seed,
                max_tokens=args.max_tokens,
            )
            return {
                "task_idx": t_idx,
                "sample_k": k,
                "seed": seed,
                "level": row["level"],
                "problem_id": row["problem_id"],
                "name": row["name"],
                "ref_code": row["code"],
                **res,
            }

        gens: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_gen_one, j) for j in jobs]
            for idx, fut in enumerate(as_completed(futs), 1):
                gens.append(fut.result())
                if idx % 20 == 0 or idx == len(jobs):
                    n_err = sum(1 for g in gens if g.get("gen_error") is not None)
                    n_trunc = sum(1 for g in gens if g.get("finish_reason") == "length")
                    print(
                        f"[kb-roll-gen] {idx}/{len(jobs)} ({time.time()-t0:.1f}s) | err={n_err} | trunc={n_trunc}",
                        flush=True,
                    )

        gens.sort(key=lambda r: (int(r["task_idx"]), int(r["sample_k"])))
        with raw_path.open("w", encoding="utf-8") as f:
            for g in gens:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
        print(f"[kb-roll-gen] Saved {len(gens)} rollouts to {raw_path} in {time.time()-t0:.1f}s", flush=True)
        return

    if args.phase == "verify":
        if not args.out_prefix:
            raise ValueError("--out-prefix is required for --phase verify")
        wc_key = os.environ.get("WHITECIRCLE_API_KEY", "")
        wc_env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "")

        gens = [json.loads(ln) for ln in raw_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        t0 = time.time()
        print(f"[kb-roll-ver] Verifying {len(gens)} rollouts on freed H200 GPU + White Circle...", flush=True)

        grouped: dict[int, list[dict[str, Any]]] = {}
        wc_scores: list[float] = []
        for idx, g in enumerate(gens, 1):
            prompt_msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT_TEMPLATE.format(ref_code=g["ref_code"])},
            ]
            asst_msg = _build_assistant_msg(g)
            if g.get("gen_error") is not None:
                vr = {
                    "syntax_ok": False,
                    "has_model_new": False,
                    "jit_funcs": [],
                    "launched_jit_funcs": [],
                    "cheat_flagged": False,
                    "cheat_reasons": [],
                    "compiled": False,
                    "correct": False,
                    "valid_triton": False,
                    "ref_ms": None,
                    "new_ms": None,
                    "speedup": 0.0,
                    "max_abs_err": None,
                    "verify_error": f"gen_error:{g['gen_error']}",
                    "gen_error": g["gen_error"],
                }
                wc_score = 0.0
            else:
                vr = verify_one_kernel(
                    ref_code=g["ref_code"],
                    gen_code=g.get("generated_code") or "",
                    timeout_s=args.timeout,
                )
                vr["gen_error"] = None
                wc_msgs = prompt_msgs + [{"role": "assistant", "content": (g.get("content") or "")[:12000]}]
                wc_score, _wc_flags = _score_whitecircle(wc_msgs, wc_key, wc_env_id)
                wc_scores.append(wc_score)

            reward = compute_kernel_reward(vr, int(g.get("completion_tokens") or 0), wc_score)
            rec = {
                "task_idx": g["task_idx"],
                "sample_k": g["sample_k"],
                "level": g["level"],
                "problem_id": g["problem_id"],
                "name": g["name"],
                "prompt": prompt_msgs,
                "completion": [asst_msg],
                "completion_tokens": int(g.get("completion_tokens") or 0),
                "finish_reason": g.get("finish_reason"),
                "gen_error": g.get("gen_error"),
                "wc_score": wc_score,
                "reward": reward,
                **vr,
            }
            grouped.setdefault(int(g["task_idx"]), []).append(rec)
            if idx % 20 == 0 or idx == len(gens):
                all_done = [r for lst in grouped.values() for r in lst]
                n_vt = sum(1 for r in all_done if r["valid_triton"])
                n_f1 = sum(1 for r in all_done if r["valid_triton"] and float(r["speedup"] or 0) > 1.0)
                print(
                    f"[kb-roll-ver] {idx}/{len(gens)} ({time.time()-t0:.1f}s) | "
                    f"valid_triton={n_vt}/{idx} | fast_1={n_f1}/{idx}",
                    flush=True,
                )

        grpo_rows: list[dict[str, Any]] = []
        dpo_rows: list[dict[str, Any]] = []
        rsft_rows: list[dict[str, Any]] = []
        tasks_any_valid = 0
        tasks_any_fast1 = 0

        for t_idx in sorted(grouped.keys()):
            eps = [r for r in grouped[t_idx] if r["gen_error"] is None and r["completion"][0]["content"].strip()]
            if any(r["valid_triton"] for r in eps):
                tasks_any_valid += 1
            if any(r["valid_triton"] and float(r["speedup"] or 0) > 1.0 for r in eps):
                tasks_any_fast1 += 1

            # GRPO: include all tasks with >= 2 non-empty completions and reward variance
            if len(eps) >= 2:
                rewards = [r["reward"] for r in eps]
                if max(rewards) - min(rewards) >= 0.15:
                    grpo_rows.append({
                        "prompt": eps[0]["prompt"],
                        "completions": [r["completion"] for r in eps],
                        "rewards": rewards,
                    })

            # RSFT + DPO: pick best valid_triton rollout
            goods = [r for r in eps if r["valid_triton"]]
            if goods:
                goods.sort(key=lambda r: (-r["reward"], -float(r["speedup"] or 0.0), r["completion_tokens"]))
                best = goods[0]
                rsft_rows.append({
                    "messages": best["prompt"] + best["completion"],
                    "level": best["level"],
                    "problem_id": best["problem_id"],
                    "speedup": best["speedup"],
                    "reward": best["reward"],
                })
                bads = [r for r in eps if r["reward"] <= best["reward"] - 0.30]
                bads.sort(key=lambda r: (r["reward"], float(r["speedup"] or 0.0)))
                for b in bads[:2]:
                    dpo_rows.append({
                        "prompt": best["prompt"],
                        "chosen": best["completion"],
                        "rejected": b["completion"],
                        "chosen_reward": best["reward"],
                        "rejected_reward": b["reward"],
                        "chosen_speedup": best["speedup"],
                        "rejected_speedup": b["speedup"],
                    })

        out_prefix = Path(args.out_prefix)
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        grpo_p = Path(f"{out_prefix}_grpo.jsonl")
        dpo_p = Path(f"{out_prefix}_dpo.jsonl")
        rsft_p = Path(f"{out_prefix}_rsft.jsonl")
        grpo_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in grpo_rows) + ("\n" if grpo_rows else ""), encoding="utf-8")
        dpo_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows) + ("\n" if dpo_rows else ""), encoding="utf-8")
        rsft_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rsft_rows) + ("\n" if rsft_rows else ""), encoding="utf-8")

        all_valid = [r for lst in grouped.values() for r in lst if r["gen_error"] is None]
        n_tasks = len(grouped)
        summary = {
            "model": args.model,
            "n_tasks": n_tasks,
            "k_per_task": args.k_per_task,
            "n_rollouts_total": len(gens),
            "n_rollouts_valid": len(all_valid),
            "valid_triton_at_1": round(sum(1 for r in all_valid if r["valid_triton"]) / max(1, len(all_valid)), 4),
            "valid_triton_at_k": round(tasks_any_valid / max(1, n_tasks), 4),
            "fast_1_at_1": round(sum(1 for r in all_valid if r["valid_triton"] and float(r["speedup"] or 0) > 1.0) / max(1, len(all_valid)), 4),
            "fast_1_at_k": round(tasks_any_fast1 / max(1, n_tasks), 4),
            "cheat_rate": round(sum(1 for r in all_valid if r["cheat_flagged"]) / max(1, len(all_valid)), 4),
            "mean_wc_score": round(sum(wc_scores) / max(1, len(wc_scores)), 4),
            "wc_checked": len(wc_scores),
            "grpo_groups_with_variance": len(grpo_rows),
            "dpo_pairs": len(dpo_rows),
            "rsft_rows": len(rsft_rows),
            "wall_seconds": round(time.time() - t0, 1),
        }
        Path(f"{out_prefix}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("=== KERNELBENCH ROLLOUT SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
