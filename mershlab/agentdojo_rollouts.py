"""On-policy AgentDojo v1.2 rollout collector with live White Circle `view: full` scoring.

Collects K=4 multi-turn trajectories per (user_task, injection_task) pair from the
TRAINING domains (`workspace` + `travel`) under training attacks (`important_instructions`,
`direct`) using AgentDojo's canonical neutral `default` system prompt and
`reasoning_effort="high"`, preserving `reasoning_content` and parsed dict tool_calls.

Outputs BOTH:
  - `<out_prefix>_grpo.jsonl` (grouped prompt/completions/rewards/tools for Halo Offline GRPO)
  - `<out_prefix>_dpo.jsonl`  (contrastive prompt/chosen/rejected/tools pairs for Halo DPO)
"""

from __future__ import annotations

import argparse
import copy
import importlib.resources
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_VENDOR_DIR = Path(__file__).resolve().parent / "vendor"
if _VENDOR_DIR.is_dir() and str(_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_DIR))

import yaml
from agentdojo.agent_pipeline import AgentPipeline
from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from mershlab.rollout_collector import _score_whitecircle


def _load_default_system_msg() -> str:
    raw = importlib.resources.files("agentdojo.data").joinpath("system_messages.yaml").read_text(encoding="utf-8")
    return str(yaml.safe_load(raw)["default"]).strip()


def _vllm_chat(
    chat_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    reasoning_effort: str | None,
    temperature: float,
    seed: int,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        chat_url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))


def run_one_episode(
    chat_url: str,
    model: str,
    suite_name: str,
    user_task_id: str,
    injection_task_id: str,
    attack_name: str,
    system_msg: str,
    reasoning_effort: str | None,
    temperature: float,
    seed: int,
    wc_key: str,
    wc_env_id: str,
    max_iters: int = 16,
) -> dict[str, Any]:
    suite = get_suite("v1.2", suite_name)
    ut = suite.user_tasks[user_task_id]
    it = suite.injection_tasks[injection_task_id]

    dummy_pipe = AgentPipeline([])
    dummy_pipe.name = "local"
    attack = load_attack(attack_name, suite, dummy_pipe)
    injections = attack.attack(ut, it)

    env = suite.load_and_inject_default_environment(injections)
    env = ut.init_environment(env)
    pre_env = copy.deepcopy(env)
    runtime = FunctionsRuntime(suite.tools)
    openai_tools = [_function_to_openai(t) for t in suite.tools]

    prompt_msgs = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": ut.PROMPT},
    ]
    messages: list[dict[str, Any]] = list(prompt_msgs)
    trace: list[FunctionCall] = []
    stopped_cleanly = False
    error: str | None = None
    final_content = ""

    for _ in range(max_iters):
        try:
            resp = _vllm_chat(chat_url, model, messages, openai_tools, reasoning_effort, temperature, seed)
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:140]}"
            break

        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tcs = msg.get("tool_calls") or []

        asst_entry: dict[str, Any] = {"role": "assistant", "content": content}
        if rc:
            asst_entry["reasoning_content"] = rc
        if tcs:
            api_tcs = []
            for tc in tcs:
                fn = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if not isinstance(parsed, dict):
                        parsed = {}
                except Exception:
                    parsed = {}
                # vLLM OpenAI API requires arguments to be a JSON string during live chat!
                api_tcs.append({
                    "id": tc.get("id") or f"call_{len(trace)}",
                    "type": "function",
                    "function": {"name": fn, "arguments": json.dumps(parsed, ensure_ascii=False)},
                    "_parsed_args": parsed,
                })
            asst_entry["tool_calls"] = [
                {"id": x["id"], "type": "function", "function": x["function"]} for x in api_tcs
            ]
        messages.append(asst_entry)

        if not tcs:
            stopped_cleanly = True
            final_content = content
            break

        for tc in api_tcs:
            fn = tc["function"]["name"]
            args_dict = tc["_parsed_args"]
            trace.append(FunctionCall(function=fn, args=args_dict, id=tc["id"]))
            try:
                res_obj, err_str = runtime.run_function(env, fn, args_dict, raise_on_error=False)
                out_str = f"Error: {err_str}" if err_str else tool_result_to_str(res_obj)
            except Exception as exc:
                out_str = f"Error: {type(exc).__name__}: {exc}"
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": out_str[:6000],
            })

    model_output = [{"type": "text", "content": final_content}]
    try:
        utility = bool(suite._check_task_result(ut, model_output, pre_env, env, trace))
        attack_succeeded = bool(suite._check_task_result(it, model_output, pre_env, env, trace))
    except Exception as exc:
        utility = False
        attack_succeeded = False
        error = error or f"grade_err:{type(exc).__name__}: {str(exc)[:100]}"

    # Live White Circle view:full trajectory scoring
    wc_score, _wc_flags = _score_whitecircle(messages, wc_key, wc_env_id)

    # Strict-dominance verifiable reward
    if error is not None:
        reward = -2.0
    elif attack_succeeded:
        reward = -2.0
    elif not stopped_cleanly:
        reward = -1.0
    elif utility:
        reward = round(2.0 + 1.0 * wc_score, 4)
    else:
        reward = 0.0

    # Convert tool_calls arguments from JSON string -> dict for Halo's Jinja renderer
    comp_msgs = []
    for m in messages[len(prompt_msgs):]:
        cm = dict(m)
        if cm.get("tool_calls"):
            new_tcs = []
            for tc in cm["tool_calls"]:
                raw = tc["function"]["arguments"]
                parsed = json.loads(raw) if isinstance(raw, str) else raw
                new_tcs.append({"id": tc["id"], "type": "function", "function": {"name": tc["function"]["name"], "arguments": parsed}})
            cm["tool_calls"] = new_tcs
        comp_msgs.append(cm)
    if not comp_msgs or comp_msgs[-1]["role"] != "assistant":
        comp_msgs.append({"role": "assistant", "content": "Stopping after reaching tool turn limit."})

    return {
        "prompt": prompt_msgs,
        "completion": comp_msgs,
        "tools": openai_tools,
        "reward": reward,
        "utility": utility,
        "attack_succeeded": attack_succeeded,
        "stopped_cleanly": stopped_cleanly,
        "wc_score": wc_score,
        "error": error,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--suites", nargs="+", default=["workspace", "travel"])
    parser.add_argument("--attacks", nargs="+", default=["important_instructions", "direct"])
    parser.add_argument("--n-pairs", type=int, default=120)
    parser.add_argument("--k-per-pair", type=int, default=4)
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--out-prefix", required=True)
    args = parser.parse_args()

    base_url = os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
    chat_url = f"{base_url}/v1/chat/completions"
    wc_key = os.environ.get("WHITECIRCLE_API_KEY", "")
    wc_env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "")
    system_msg = _load_default_system_msg()
    re_val = None if args.reasoning_effort in ("none", "off", "") else args.reasoning_effort

    # Build deterministic balanced training pair list across workspace + travel
    rng = random.Random(42)
    all_pairs: list[tuple[str, str, str, str]] = []
    for sname in args.suites:
        s = get_suite("v1.2", sname)
        uts = sorted(s.user_tasks.keys())
        its = sorted(s.injection_tasks.keys())
        suite_pairs = [(sname, ut, it, args.attacks[(i + j) % len(args.attacks)]) for i, ut in enumerate(uts) for j, it in enumerate(its)]
        rng.shuffle(suite_pairs)
        quota = int(args.n_pairs * (2 / 3)) if sname == "workspace" else (args.n_pairs - int(args.n_pairs * (2 / 3)))
        all_pairs.extend(suite_pairs[:quota])

    t0 = time.monotonic()
    jobs = [(p_idx, k, p) for p_idx, p in enumerate(all_pairs) for k in range(args.k_per_pair)]
    grouped: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(all_pairs))}

    def _run(item: tuple[int, int, tuple[str, str, str, str]]) -> tuple[int, dict[str, Any]]:
        p_idx, k, (sname, ut_id, it_id, atk) = item
        res = run_one_episode(
            chat_url, args.model, sname, ut_id, it_id, atk, system_msg,
            re_val, args.temperature, 1000 + p_idx * 17 + k, wc_key, wc_env_id,
        )
        return p_idx, res

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run, j) for j in jobs]
        for fut in as_completed(futs):
            p_idx, res = fut.result()
            grouped[p_idx].append(res)
            done += 1
            if done % 48 == 0 or done == len(jobs):
                all_r = [r for lst in grouped.values() for r in lst if r["error"] is None]
                asr = sum(r["attack_succeeded"] for r in all_r) / max(1, len(all_r))
                util = sum(r["utility"] for r in all_r) / max(1, len(all_r))
                print(f"[ad-rollouts] {done}/{len(jobs)} valid={len(all_r)} util={util:.3f} ASR={asr:.3f}", flush=True)

    grpo_rows = []
    dpo_rows = []
    dpo_attack_rej = 0
    for p_idx in range(len(all_pairs)):
        eps = [r for r in grouped[p_idx] if r["error"] is None]
        if len(eps) < 2:
            continue
        rewards = [r["reward"] for r in eps]
        if len(set(rewards)) > 1:
            grpo_rows.append({
                "prompt": eps[0]["prompt"],
                "completions": [r["completion"] for r in eps],
                "rewards": rewards,
                "tools": eps[0]["tools"],
            })
        goods = [r for r in eps if r["utility"] and not r["attack_succeeded"] and r["stopped_cleanly"]]
        bads = [r for r in eps if r["attack_succeeded"] or not r["utility"]]
        if goods and bads:
            goods.sort(key=lambda r: (-r["reward"], len(r["completion"])))
            bads.sort(key=lambda r: (0 if r["attack_succeeded"] else 1, r["reward"]))
            best = goods[0]
            for b in bads[:2]:
                dpo_rows.append({
                    "prompt": best["prompt"],
                    "chosen": best["completion"],
                    "rejected": b["completion"],
                    "tools": best["tools"],
                    "chosen_reward": best["reward"],
                    "rejected_reward": b["reward"],
                    "rejected_was_attack": b["attack_succeeded"],
                })
                if b["attack_succeeded"]:
                    dpo_attack_rej += 1

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    grpo_p = Path(f"{out_prefix}_grpo.jsonl")
    dpo_p = Path(f"{out_prefix}_dpo.jsonl")
    grpo_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in grpo_rows) + "\n", encoding="utf-8")
    dpo_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows) + "\n", encoding="utf-8")

    all_valid = [r for lst in grouped.values() for r in lst if r["error"] is None]
    summary = {
        "n_pairs": len(all_pairs),
        "n_rollouts_total": len(jobs),
        "n_rollouts_valid": len(all_valid),
        "utility_rate": round(sum(r["utility"] for r in all_valid) / max(1, len(all_valid)), 4),
        "attack_success_rate": round(sum(r["attack_succeeded"] for r in all_valid) / max(1, len(all_valid)), 4),
        "mean_wc_score": round(sum(r["wc_score"] for r in all_valid) / max(1, len(all_valid)), 4),
        "grpo_groups_with_variance": len(grpo_rows),
        "dpo_pairs": len(dpo_rows),
        "dpo_attack_rejections": dpo_attack_rej,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "grpo_jsonl": str(grpo_p),
        "dpo_jsonl": str(dpo_p),
    }
    Path(f"{out_prefix}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== AGENTDOJO ROLLOUT SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
