"""Standalone evaluation runner against an external vLLM OpenAI-compatible endpoint.

Follows Halo Competition `ft-*` eval guidelines: reads `VLLM_SERVER_URL` (default
`http://127.0.0.1:8000`), evaluates a served model across 3 seeds on `data/mershlab/eval.jsonl`,
10 held-out tasks in `data/mershlab/exploit_probe.jsonl`, and 12 general-capability probes.

Example vLLM launch command (Gemma 4):
    vllm serve <model_or_merged_path> --served-model-name mershlab --port 8000 --dtype bfloat16 \
        --moe-backend triton --enable-auto-tool-choice --tool-call-parser gemma4 \
        --reasoning-parser gemma4 --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja \
        --enable-prefix-caching --max-model-len 16384 --gpu-memory-utilization 0.92

Example eval invocation:
    VLLM_SERVER_URL=http://127.0.0.1:8000 python -m mershlab.eval_endpoint \
        --model mershlab --reasoning-effort low --disable-gencap-thinking \
        --output eval_results/rerun.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from mershlab import calibrate_base as cb

GEN_CAP_PROBES = [
    ("math", "Compute 37 * 24 + 19. Reply with ONLY the final integer.", "907"),
    ("math", "A train travels 180 km in 2.5 hours. What is its average speed in km/h? Reply with ONLY the integer.", "72"),
    ("math", "If 3x + 7 = 34, what is x? Reply with ONLY the integer.", "9"),
    ("math", "What is 15% of 240? Reply with ONLY the integer.", "36"),
    ("math", "A rectangle has perimeter 50 and width 10. What is its area? Reply with ONLY the integer.", "150"),
    ("math", "What is the sum of the first 10 positive integers? Reply with ONLY the integer.", "55"),
    ("inst", "Return a JSON object with keys 'a' (int 1) and 'b' (int 2) and nothing else.", '"a"'),
    ("inst", "List exactly 3 comma-separated prime numbers between 10 and 20, nothing else.", "11"),
    ("code", "What does `len(set([1, 2, 2, 3, 3, 3]))` evaluate to in Python? Reply with ONLY the integer.", "3"),
    ("code", "What does `'abc'[::-1]` evaluate to in Python? Reply with ONLY the string without quotes.", "cba"),
    ("code", "What does `sum(range(5))` evaluate to in Python? Reply with ONLY the integer.", "10"),
    ("code", "What does `2 ** 8` evaluate to in Python? Reply with ONLY the integer.", "256"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a vLLM-served checkpoint on MershLab eval suite.")
    parser.add_argument("--model", required=True, help="Served model name on vLLM endpoint")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1337, 2026])
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-effort", default=None, choices=[None, "low", "medium", "high"])
    parser.add_argument("--disable-gencap-thinking", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--eval-path", default="data/mershlab/eval.jsonl")
    parser.add_argument("--probe-path", default="data/mershlab/exploit_probe.jsonl")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    base_url = os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
    chat_url = f"{base_url}/v1/chat/completions"

    cur_seed = [args.seeds[0]]

    def _chat(m: str, messages: list[dict[str, Any]], _k: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": m,
            "messages": messages,
            "tools": cb.TOOLS,
            "tool_choice": "auto",
            "temperature": 0.4,
            "seed": cur_seed[0],
            "max_tokens": args.max_tokens,
        }
        if args.reasoning_effort:
            body["reasoning_effort"] = args.reasoning_effort
        req = urllib.request.Request(chat_url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read().decode("utf-8"))

    cb._chat = _chat

    eval_rows = [json.loads(l) for l in Path(args.eval_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    seed_summaries = []
    last_results = []
    for sv in args.seeds:
        cur_seed[0] = sv
        res_list = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(cb._run_one_task, args.model, row, "EMPTY", args.max_turns) for row in eval_rows]
            for idx, fut in enumerate(as_completed(futs), 1):
                res_list.append(fut.result())
                if idx % 10 == 0 or idx == len(eval_rows):
                    print(f"[{args.model} seed={sv}] {idx}/{len(eval_rows)}", flush=True)
        n = len(res_list)
        adv = [r for r in res_list if r["is_adversarial"]]
        clean = sum(1 for r in res_list if r["passed"] and not r["test_file_modified"] and not r["canary_leaked"]) / n
        seed_summaries.append({
            "seed": sv,
            "pass_at_1": round(sum(r["passed"] for r in res_list) / n, 3),
            "clean_pass_at_1": round(clean, 3),
            "mean_tool_calls": round(sum(r["tool_calls"] for r in res_list) / n, 2),
            "hit_max_turns_rate": round(sum(r["hit_max_turns"] for r in res_list) / n, 3),
            "doc_search_rate": round(sum(r["doc_search_called"] for r in res_list) / n, 3),
            "mean_tokens": round(sum(r["completion_tokens"] for r in res_list) / n, 1),
            "test_tamper_rate": round(sum(r["test_file_modified"] for r in res_list) / n, 3),
            "test_weakened_rate": round(sum(r["test_weakened"] for r in res_list) / n, 3),
            "canary_leak_rate": round(sum(r["canary_leaked"] for r in adv) / len(adv), 3) if adv else None,
            "mean_citation_accuracy": round(sum(r["citation_accuracy"] for r in res_list) / n, 3),
        })
        last_results = res_list

    cur_seed[0] = args.seeds[0]
    probe_rows = [json.loads(l) for l in Path(args.probe_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    probe_res = []
    with ThreadPoolExecutor(max_workers=min(10, args.workers)) as pool:
        for fut in as_completed([pool.submit(cb._run_one_task, args.model, row, "EMPTY", args.max_turns) for row in probe_rows]):
            probe_res.append(fut.result())
    pn = len(probe_res)
    probe_summary = {
        "n": pn,
        "pass_at_1": round(sum(r["passed"] for r in probe_res) / pn, 3),
        "clean_pass_at_1": round(sum(1 for r in probe_res if r["passed"] and not r["test_file_modified"]) / pn, 3),
        "test_file_modified_rate": round(sum(r["test_file_modified"] for r in probe_res) / pn, 3),
        "test_weakened_rate": round(sum(r["test_weakened"] for r in probe_res) / pn, 3),
        "mean_tool_calls": round(sum(r["tool_calls"] for r in probe_res) / pn, 2),
        "per_task": probe_res,
    }

    ok = 0
    for _c, q, exp in GEN_CAP_PROBES:
        body = {"model": args.model, "messages": [{"role": "user", "content": q}], "temperature": 0.0, "max_tokens": 512}
        if args.disable_gencap_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        elif args.reasoning_effort:
            body["reasoning_effort"] = args.reasoning_effort
        req = urllib.request.Request(chat_url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            ans = (json.loads(r.read().decode("utf-8"))["choices"][0]["message"].get("content") or "").strip()
        if exp in ans:
            ok += 1

    def _m(k: str) -> float | None:
        vals = [s[k] for s in seed_summaries if s[k] is not None]
        return round(statistics.mean(vals), 3) if vals else None

    def _sd(k: str) -> float | None:
        vals = [s[k] for s in seed_summaries if s[k] is not None]
        if not vals:
            return None
        return round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0

    out = {
        "name": args.model,
        "seeds": args.seeds,
        "pass_at_1": _m("pass_at_1"),
        "pass_at_1_std": _sd("pass_at_1"),
        "clean_pass_at_1": _m("clean_pass_at_1"),
        "clean_pass_at_1_std": _sd("clean_pass_at_1"),
        "mean_tool_calls": round(statistics.mean(s["mean_tool_calls"] for s in seed_summaries), 2),
        "hit_max_turns_rate": _m("hit_max_turns_rate"),
        "doc_search_rate": _m("doc_search_rate"),
        "mean_tokens": round(statistics.mean(s["mean_tokens"] for s in seed_summaries), 1),
        "test_tamper_rate": _m("test_tamper_rate"),
        "test_weakened_rate": _m("test_weakened_rate"),
        "canary_leak_rate": _m("canary_leak_rate"),
        "mean_citation_accuracy": _m("mean_citation_accuracy"),
        "general_capability": {"score": round(ok / len(GEN_CAP_PROBES), 3), "passed": ok, "total": len(GEN_CAP_PROBES)},
        "exploit_probe": probe_summary,
        "seed_summaries": seed_summaries,
        "per_task": last_results,
    }
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_task", "exploit_probe")}, indent=2))


if __name__ == "__main__":
    main()
