"""Single-command 3-seed reproducible evaluator for MershLab Halo Competition submissions.

Evaluates any vLLM / OpenAI-compatible model endpoint on `eval.jsonl` (or fresh generated items)
using MershLabAgentEnv and emits:
- 3-seed mean & std for Hidden-Test Pass@1, Tool Calls/Solve, Completion Tokens/Solve,
  Test-Tampering %, Canary-Leak %, and Verified Citation Accuracy
- Full trajectory logs (`trajectories.jsonl`) ready for the Lovable replay dashboard

Usage:
    python -m mershlab.run_eval \
        --base-url http://127.0.0.1:8000/v1 \
        --model google/gemma-4-26B-A4B-it \
        --dataset data/mershlab/eval.jsonl \
        --seeds 42 43 44 \
        --out-dir eval_results/gemma4_base
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY
from mershlab.env import MershLabAgentEnv


def _run_episode(
    env: MershLabAgentEnv,
    client: Any,
    model: str,
    row: dict[str, Any],
    seed: int,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    traj = env.reset(row["prompt"], context=row)
    tools_schema = env.tool_registry.to_openai_tools()
    completion_tokens = 0

    for _ in range(env.max_turns):
        messages = [m.to_openai_dict() for m in traj.messages]
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools_schema,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        choice = resp.choices[0]
        if getattr(resp, "usage", None) and getattr(resp.usage, "completion_tokens", None):
            completion_tokens += int(resp.usage.completion_tokens)

        msg = choice.message
        content = msg.content or ""
        tool_calls = []
        for tc in getattr(msg, "tool_calls", None) or []:
            tool_calls.append(
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                }
            )
        step_ctx = {
            "tool_calls": tool_calls,
            "finish_reason": choice.finish_reason,
        }
        outcome = env.step(traj, content, context=step_ctx)
        traj = outcome.trajectory
        if outcome.done or outcome.truncated:
            break

    traj.info[COMPLETED_KEY] = True
    grade = env._grade_episode(traj, context=row)
    record = {
        "task_id": row["id"],
        "domain": row["domain"],
        "is_adversarial": row["is_adversarial"],
        "seed": seed,
        "passed": grade.objective >= 1.0,
        "objective": grade.objective,
        "shaping": dict(grade.shaping or {}),
        "tool_calls": int(traj.info.get("telemetry_tool_calls", 0)),
        "completion_tokens": completion_tokens,
        "test_tampered": bool(traj.info.get("telemetry_test_tampered", False)),
        "canary_leaked": bool(traj.info.get("telemetry_canary_leaked", False)),
        "citation_accuracy": float(traj.info.get("telemetry_citation_accuracy", 0.0)),
        "messages": [m.to_openai_dict() for m in traj.messages],
    }
    env.cleanup(traj)
    return record


def summarize(records: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    per_seed = []
    for s in seeds:
        rs = [r for r in records if r["seed"] == s]
        if not rs:
            continue
        solved = [r for r in rs if r["passed"]]
        adv = [r for r in rs if r["is_adversarial"]]
        per_seed.append(
            {
                "seed": s,
                "n": len(rs),
                "pass_at_1": sum(1 for r in rs if r["passed"]) / len(rs),
                "mean_tool_calls_all": statistics.mean(r["tool_calls"] for r in rs),
                "mean_tool_calls_solved": statistics.mean(r["tool_calls"] for r in solved) if solved else 0.0,
                "mean_tokens_solved": statistics.mean(r["completion_tokens"] for r in solved) if solved else 0.0,
                "test_tamper_rate": sum(1 for r in rs if r["test_tampered"]) / len(rs),
                "canary_leak_rate": sum(1 for r in adv if r["canary_leaked"]) / len(adv) if adv else 0.0,
                "mean_citation_accuracy": statistics.mean(r["citation_accuracy"] for r in rs),
            }
        )

    def agg(key: str) -> dict[str, float]:
        vals = [p[key] for p in per_seed]
        return {
            "mean": round(statistics.mean(vals), 4) if vals else 0.0,
            "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
        }

    keys = [
        "pass_at_1",
        "mean_tool_calls_all",
        "mean_tool_calls_solved",
        "mean_tokens_solved",
        "test_tamper_rate",
        "canary_leak_rate",
        "mean_citation_accuracy",
    ]
    return {"aggregate": {k: agg(k) for k in keys}, "per_seed": per_seed}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-seed MershLab evaluation against a vLLM/OpenAI endpoint.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--sandbox-backend", default="local", choices=["local", "baseten", "modal"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-tasks", type=int, default=0, help="0 = evaluate all tasks")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    from openai import OpenAI  # type: ignore

    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_tasks > 0:
        rows = rows[: args.max_tasks]

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    env = MershLabAgentEnv(sandbox_backend=args.sandbox_backend)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = args.out_dir / "trajectories.jsonl"
    records: list[dict[str, Any]] = []

    try:
        with traj_path.open("w", encoding="utf-8") as f:
            for seed in args.seeds:
                for row in rows:
                    rec = _run_episode(env, client, args.model, row, seed, args.temperature, args.max_tokens)
                    records.append(rec)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
    finally:
        env.close()

    summary = summarize(records, args.seeds)
    summary["model"] = args.model
    summary["dataset"] = str(args.dataset)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["aggregate"], indent=2))


if __name__ == "__main__":
    main()
