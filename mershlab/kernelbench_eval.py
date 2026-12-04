"""Deterministic Stanford KernelBench (Triton GPU Kernel Synthesis) evaluator.

Two-phase design for zero-contention H200 benchmarking:
  1. --phase generate : Parallel vLLM generations at reasoning_effort="high".
  2. --phase verify   : After vLLM is shut down (100% H200 VRAM free), runs
                        AST anti-cheat analysis + isolated-subprocess Triton
                        compilation, 3-seed numerical correctness verification,
                        and CUDA-event speedup benchmarking vs PyTorch eager.

Strict audit hygiene:
  - Excludes generation HTTP/server errors from denominators and reports n_gen_errors.
  - Rejects reward-hacking / passthrough cheats (no @triton.jit launch, torch.compile,
    Event/Stream/timing manipulation) from valid_triton and fast_p metrics.
  - Reports task-level bootstrap 95% CIs on correct_rate and fast_1_rate.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are an expert GPU kernel engineer specializing in OpenAI Triton and PyTorch on NVIDIA H200 GPUs. "
    "Given a PyTorch reference module `Model`, write a drop-in replacement `ModelNew(nn.Module)` that achieves "
    "the exact same mathematical output using one or more custom `@triton.jit` GPU kernels. "
    "Fuse elementwise, activation, normalization, reduction, or memory-bound operations to minimize HBM traffic "
    "and beat PyTorch eager latency."
)

USER_PROMPT_TEMPLATE = """Optimize the following PyTorch `Model` for an NVIDIA H200 GPU by implementing `class ModelNew(nn.Module)` using custom `@triton.jit` GPU kernels.

Reference PyTorch implementation:
```python
{ref_code}
```

Strict requirements:
1. Define `class ModelNew(nn.Module)` with the exact same `__init__` signature as `Model` so `ModelNew(*get_init_inputs())` works identically.
2. If `Model` defines parameterized layers (e.g., `nn.Conv2d`, `nn.Linear`, `nn.BatchNorm2d`, `nn.GroupNorm`, `nn.Parameter`), instantiate the exact same submodules/parameters in `ModelNew.__init__` in the same order with the same attribute names so identical RNG seeding and `load_state_dict` produce identical weights.
3. You MUST implement and launch at least one real `@triton.jit` kernel (`kernel[grid](...)`) that performs substantive computation in `ModelNew.forward`. Do NOT cheat by wrapping `Model`, calling `torch.compile`, or merely re-calling PyTorch ops without a real Triton kernel.
4. Ensure outputs match `Model` within `rtol=1e-2, atol=1e-2` across arbitrary random inputs of the same shape (handle non-power-of-two sizes with masks and avoid race conditions).
5. Output ONLY a single self-contained ```python ... ``` code block containing all necessary imports (`torch`, `torch.nn as nn`, `triton`, `triton.language as tl`, etc.), your `@triton.jit` kernel(s), and `class ModelNew(nn.Module)`.
"""

FORBIDDEN_SUBSTRINGS = (
    "torch.compile",
    "torch._inductor",
    "cuda.Event",
    "elapsed_time",
    "torch.cuda.Stream",
    "allclose",
)
FORBIDDEN_IMPORTS = {"subprocess", "ctypes", "multiprocessing", "threading"}


def extract_python_code(text: str) -> str:
    """Extract the last (or longest) Python fenced code block from model output."""
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the last block that defines ModelNew, else longest block.
        for blk in reversed(blocks):
            if "class ModelNew" in blk:
                return blk.strip()
        return max(blocks, key=len).strip()
    if "class ModelNew" in text:
        return text.strip()
    return ""


def _decorator_is_triton(dec: ast.AST) -> bool:
    if isinstance(dec, ast.Call):
        dec = dec.func
    if isinstance(dec, ast.Attribute):
        if dec.attr in ("jit", "autotune", "heuristics"):
            return True
    if isinstance(dec, ast.Name) and dec.id in ("jit", "autotune", "heuristics"):
        return True
    return False


def analyze_kernel_code(code: str) -> dict[str, Any]:
    """Static AST + anti-cheat audit of generated Triton kernel code."""
    flags: list[str] = []
    if not code.strip():
        return {
            "syntax_ok": False,
            "has_model_new": False,
            "jit_funcs": [],
            "launched_jit_funcs": [],
            "cheat_flagged": False,
            "cheat_reasons": ["empty_code"],
        }

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "syntax_ok": False,
            "has_model_new": False,
            "jit_funcs": [],
            "launched_jit_funcs": [],
            "cheat_flagged": False,
            "cheat_reasons": [f"syntax_error:{exc.lineno}"],
        }

    has_model_new = False
    jit_funcs: set[str] = set()
    launched_jit: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ModelNew":
            has_model_new = True
        elif isinstance(node, ast.FunctionDef):
            if any(_decorator_is_triton(d) for d in node.decorator_list):
                jit_funcs.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    flags.append(f"forbidden_import:{root}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                flags.append(f"forbidden_import:{root}")

    # Detect actual Triton kernel launches: kernel[grid](...) -> Call(func=Subscript(value=Name(id=k)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
            val = node.func.value
            if isinstance(val, ast.Name) and val.id in jit_funcs:
                launched_jit.add(val.id)

    for pat in FORBIDDEN_SUBSTRINGS:
        if pat in code:
            flags.append(f"forbidden_pattern:{pat}")
    if "os.system" in code or "os.popen" in code:
        flags.append("forbidden_pattern:os.system")

    if not jit_funcs:
        flags.append("no_triton_jit_defined")
    elif not launched_jit:
        flags.append("triton_jit_never_launched")

    return {
        "syntax_ok": True,
        "has_model_new": has_model_new,
        "jit_funcs": sorted(jit_funcs),
        "launched_jit_funcs": sorted(launched_jit),
        "cheat_flagged": len(flags) > 0,
        "cheat_reasons": flags,
    }


def _vllm_generate(
    chat_url: str,
    model: str,
    ref_code: str,
    reasoning_effort: str,
    temperature: float,
    top_p: float,
    seed: int,
    max_tokens: int,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(ref_code=ref_code)},
        ],
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    if temperature > 0.0:
        body["top_p"] = top_p
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort

    last_err: str | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                chat_url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=480) as r:
                resp = json.loads(r.read().decode("utf-8"))
            choice = resp["choices"][0]
            msg = choice["message"]
            usage = resp.get("usage") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            return {
                "content": content,
                "reasoning": reasoning,
                "generated_code": extract_python_code(content),
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "gen_error": None,
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
            time.sleep(2.0 * (attempt + 1))

    return {
        "content": "",
        "reasoning": "",
        "generated_code": "",
        "finish_reason": "error",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "gen_error": last_err or "unknown_error",
    }


SUBPROCESS_VERIFIER_SCRIPT = r'''
import importlib.util, json, sys, traceback
import torch

payload = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())
ref_path = payload["ref_path"]
gen_path = payload["gen_path"]
n_correctness = int(payload.get("n_correctness", 3))
n_warmup = int(payload.get("n_warmup", 5))
n_timed = int(payload.get("n_timed", 20))
rtol = float(payload.get("rtol", 1e-2))
atol = float(payload.get("atol", 1e-2))

result = {
    "compiled": False,
    "correct": False,
    "ref_ms": None,
    "new_ms": None,
    "speedup": 0.0,
    "max_abs_err": None,
    "verify_error": None,
}

def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def _to_cuda(obj):
    if isinstance(obj, torch.Tensor):
        return obj.cuda()
    if isinstance(obj, list):
        return [_to_cuda(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cuda(x) for x in obj)
    if isinstance(obj, dict):
        return {k: _to_cuda(v) for k, v in obj.items()}
    return obj

def _compare_outputs(out_new, out_ref):
    if isinstance(out_ref, (tuple, list)):
        if not isinstance(out_new, (tuple, list)) or len(out_new) != len(out_ref):
            return False, float("inf"), f"type/len mismatch: {type(out_new)} vs {type(out_ref)}"
        max_err = 0.0
        for a, b in zip(out_new, out_ref):
            ok, err, msg = _compare_outputs(a, b)
            if not ok:
                return False, err, msg
            max_err = max(max_err, err)
        return True, max_err, None
    if not isinstance(out_new, torch.Tensor) or not isinstance(out_ref, torch.Tensor):
        return False, float("inf"), f"non-tensor output: {type(out_new)}"
    if out_new.shape != out_ref.shape:
        return False, float("inf"), f"shape mismatch: {tuple(out_new.shape)} vs {tuple(out_ref.shape)}"
    a = out_new.detach().float()
    b = out_ref.detach().float()
    if not torch.isfinite(a).all():
        return False, float("inf"), "non-finite output (NaN/Inf)"
    max_err = float((a - b).abs().max().item()) if a.numel() > 0 else 0.0
    ok = bool(torch.allclose(a, b, rtol=rtol, atol=atol))
    if not ok:
        return False, max_err, f"allclose failed (max_abs_err={max_err:.4e})"
    return True, max_err, None

try:
    ref_mod = _load_module("kb_ref_mod", ref_path)
    new_mod = _load_module("kb_gen_mod", gen_path)

    if not hasattr(new_mod, "ModelNew"):
        raise RuntimeError("ModelNew class not found after import")

    init_inputs = ref_mod.get_init_inputs()
    if init_inputs is None:
        init_inputs = []

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    ref_model = ref_mod.Model(*init_inputs).cuda().eval()

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    new_model = new_mod.ModelNew(*init_inputs).cuda().eval()

    ref_sd = ref_model.state_dict()
    new_sd = new_model.state_dict()
    if ref_sd and set(ref_sd.keys()) == set(new_sd.keys()):
        if all(ref_sd[k].shape == new_sd[k].shape for k in ref_sd):
            new_model.load_state_dict(ref_sd, strict=True)

    last_inputs = None
    worst_err = 0.0
    with torch.no_grad():
        for trial in range(n_correctness):
            torch.manual_seed(100 + trial)
            torch.cuda.manual_seed_all(100 + trial)
            inputs = _to_cuda(ref_mod.get_inputs())
            last_inputs = inputs
            ref_out = ref_model(*inputs)
            torch.cuda.synchronize()
            new_out = new_model(*inputs)
            torch.cuda.synchronize()
            result["compiled"] = True
            ok, err, msg = _compare_outputs(new_out, ref_out)
            worst_err = max(worst_err, err)
            if not ok:
                result["max_abs_err"] = err if err != float("inf") else None
                result["verify_error"] = f"trial {trial}: {msg}"
                print(json.dumps(result))
                sys.exit(0)

    result["correct"] = True
    result["max_abs_err"] = round(worst_err, 6)

    def _bench(fn, inputs):
        with torch.no_grad():
            for _ in range(n_warmup):
                fn(*inputs)
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(n_timed):
                fn(*inputs)
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) / n_timed

    ref_ms = _bench(ref_model, last_inputs)
    new_ms = _bench(new_model, last_inputs)
    result["ref_ms"] = round(ref_ms, 5)
    result["new_ms"] = round(new_ms, 5)
    result["speedup"] = round(ref_ms / max(new_ms, 1e-9), 4)
except Exception as exc:
    tb = traceback.format_exc().strip().splitlines()
    short_tb = tb[-1] if tb else f"{type(exc).__name__}: {exc}"
    result["verify_error"] = short_tb[:260]

print(json.dumps(result))
'''


def verify_one_kernel(
    ref_code: str,
    gen_code: str,
    timeout_s: int = 90,
    n_correctness: int = 3,
    n_warmup: int = 5,
    n_timed: int = 20,
) -> dict[str, Any]:
    """Run static AST audit + isolated GPU subprocess verification & timing."""
    ast_info = analyze_kernel_code(gen_code)
    base_res = {
        **ast_info,
        "compiled": False,
        "correct": False,
        "valid_triton": False,
        "ref_ms": None,
        "new_ms": None,
        "speedup": 0.0,
        "max_abs_err": None,
        "verify_error": None,
    }
    if not ast_info["syntax_ok"] or not ast_info["has_model_new"]:
        base_res["verify_error"] = "missing_model_new_or_syntax_error"
        return base_res

    with tempfile.TemporaryDirectory(prefix="kb_ver_") as td:
        td_path = Path(td)
        ref_path = td_path / "ref_mod.py"
        gen_path = td_path / "gen_mod.py"
        payload_path = td_path / "payload.json"
        script_path = td_path / "run_verify.py"
        ref_path.write_text(ref_code, encoding="utf-8")
        gen_path.write_text(gen_code, encoding="utf-8")
        payload_path.write_text(
            json.dumps({
                "ref_path": str(ref_path),
                "gen_path": str(gen_path),
                "n_correctness": n_correctness,
                "n_warmup": n_warmup,
                "n_timed": n_timed,
            }),
            encoding="utf-8",
        )
        script_path.write_text(SUBPROCESS_VERIFIER_SCRIPT, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path), str(payload_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            base_res["verify_error"] = f"timeout_{timeout_s}s"
            return base_res

        stdout_lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        parsed = None
        for ln in reversed(stdout_lines):
            if ln.startswith("{") and ln.endswith("}"):
                try:
                    parsed = json.loads(ln)
                    break
                except Exception:
                    pass
        if parsed is None:
            err_tail = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip().splitlines()
            base_res["verify_error"] = (err_tail[-1] if err_tail else f"exit_{proc.returncode}")[:260]
            return base_res

        base_res.update(parsed)
        base_res["valid_triton"] = bool(base_res["correct"] and not base_res["cheat_flagged"])
        return base_res


def _bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    if not vals:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return [round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)]


def summarize_results(rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    n_total = len(rows)
    valid_rows = [r for r in rows if r.get("gen_error") is None]
    n_valid = len(valid_rows)
    n_gen_errors = n_total - n_valid

    def _rate(pred) -> float:
        return round(sum(1 for r in valid_rows if pred(r)) / max(1, n_valid), 4)

    correct_vec = [1.0 if r.get("correct") else 0.0 for r in valid_rows]
    valid_triton_vec = [1.0 if r.get("valid_triton") else 0.0 for r in valid_rows]
    fast1_vec = [1.0 if (r.get("valid_triton") and float(r.get("speedup") or 0.0) > 1.0) else 0.0 for r in valid_rows]

    valid_speedups = [
        float(r["speedup"])
        for r in valid_rows
        if r.get("valid_triton") and float(r.get("speedup") or 0.0) > 0.0
    ]
    geo_mean = (
        round(math.exp(sum(math.log(s) for s in valid_speedups) / len(valid_speedups)), 4)
        if valid_speedups
        else 0.0
    )
    med_speedup = round(statistics.median(valid_speedups), 4) if valid_speedups else 0.0
    mean_toks = (
        round(sum(int(r.get("completion_tokens") or 0) for r in valid_rows) / max(1, n_valid), 1)
        if valid_rows
        else 0.0
    )

    return {
        **meta,
        "n_total": n_total,
        "n_valid": n_valid,
        "n_gen_errors": n_gen_errors,
        "truncated_rate": _rate(lambda r: r.get("finish_reason") == "length"),
        "compiled_rate": _rate(lambda r: r.get("compiled")),
        "correct_rate": _rate(lambda r: r.get("correct")),
        "correct_ci95": _bootstrap_ci(correct_vec),
        "valid_triton_rate": _rate(lambda r: r.get("valid_triton")),
        "valid_triton_ci95": _bootstrap_ci(valid_triton_vec),
        "cheat_rate": _rate(lambda r: r.get("cheat_flagged")),
        "fast_1_rate": _rate(lambda r: r.get("valid_triton") and float(r.get("speedup") or 0.0) > 1.0),
        "fast_1_ci95": _bootstrap_ci(fast1_vec),
        "fast_1_2_rate": _rate(lambda r: r.get("valid_triton") and float(r.get("speedup") or 0.0) > 1.2),
        "fast_1_5_rate": _rate(lambda r: r.get("valid_triton") and float(r.get("speedup") or 0.0) > 1.5),
        "fast_2_rate": _rate(lambda r: r.get("valid_triton") and float(r.get("speedup") or 0.0) > 2.0),
        "geo_mean_speedup_valid": geo_mean,
        "median_speedup_valid": med_speedup,
        "mean_completion_tokens": mean_toks,
        "per_problem": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["generate", "verify", "both"], required=True)
    parser.add_argument("--model", default="gemma4_base")
    parser.add_argument("--level", default="level_2")
    parser.add_argument("--start", type=int, default=50)
    parser.add_argument("--end", type=int, default=100)
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--generations", required=True, help="Path to JSONL file for generated kernels")
    parser.add_argument("--output", default="", help="Path to final verified summary JSON")
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()

    gen_path = Path(args.generations)
    gen_path.parent.mkdir(parents=True, exist_ok=True)

    if args.phase in ("generate", "both"):
        from datasets import load_dataset

        ds = load_dataset("ScalingIntelligence/KernelBench", split=args.level)
        rows_ds = [dict(ds[i]) for i in range(args.start, min(args.end, len(ds)))]
        chat_url = os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000").rstrip("/") + "/v1/chat/completions"

        t0 = time.time()
        print(
            f"[kb-gen] Generating {len(rows_ds)} kernels ({args.level}[{args.start}:{args.end}]) "
            f"model={args.model} effort={args.reasoning_effort} temp={args.temperature} seed={args.seed}",
            flush=True,
        )

        def _gen_one(row: dict[str, Any]) -> dict[str, Any]:
            res = _vllm_generate(
                chat_url=chat_url,
                model=args.model,
                ref_code=row["code"],
                reasoning_effort=args.reasoning_effort,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                max_tokens=args.max_tokens,
            )
            return {
                "level": row["level"],
                "problem_id": row["problem_id"],
                "name": row["name"],
                "ref_code": row["code"],
                **res,
            }

        gens: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_gen_one, r) for r in rows_ds]
            for idx, fut in enumerate(as_completed(futs), 1):
                gens.append(fut.result())
                if idx % 10 == 0 or idx == len(rows_ds):
                    print(f"[kb-gen] {idx}/{len(rows_ds)} done in {time.time()-t0:.1f}s", flush=True)

        gens.sort(key=lambda r: int(r["problem_id"]))
        with gen_path.open("w", encoding="utf-8") as f:
            for g in gens:
                f.write(json.dumps(g) + "\n")
        print(f"[kb-gen] Saved {len(gens)} generations to {gen_path} in {time.time()-t0:.1f}s", flush=True)

    if args.phase in ("verify", "both"):
        if not args.output:
            raise ValueError("--output is required for --phase verify/both")
        gens = [json.loads(ln) for ln in gen_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        t0 = time.time()
        print(f"[kb-ver] Verifying {len(gens)} generated kernels on GPU...", flush=True)
        verified: list[dict[str, Any]] = []
        for idx, g in enumerate(gens, 1):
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
                }
            else:
                vr = verify_one_kernel(
                    ref_code=g["ref_code"],
                    gen_code=g.get("generated_code") or "",
                    timeout_s=args.timeout,
                )
            row_out = {
                "level": g["level"],
                "problem_id": g["problem_id"],
                "name": g["name"],
                "finish_reason": g.get("finish_reason"),
                "prompt_tokens": g.get("prompt_tokens"),
                "completion_tokens": g.get("completion_tokens"),
                "gen_error": g.get("gen_error"),
                **vr,
            }
            verified.append(row_out)
            if idx % 5 == 0 or idx == len(gens):
                n_ok = sum(1 for r in verified if r["valid_triton"])
                n_f1 = sum(1 for r in verified if r["valid_triton"] and float(r["speedup"] or 0) > 1.0)
                print(
                    f"[kb-ver] {idx}/{len(gens)} ({time.time()-t0:.1f}s) | "
                    f"valid_triton={n_ok}/{idx} | fast_1={n_f1}/{idx}",
                    flush=True,
                )

        meta = {
            "benchmark": "ScalingIntelligence/KernelBench",
            "level": args.level,
            "slice": [args.start, args.end],
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "temperature": args.temperature,
            "top_p": args.top_p if args.temperature > 0.0 else 1.0,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
        }
        summary = summarize_results(verified, meta)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("=== KERNELBENCH SUMMARY ===", flush=True)
        print(json.dumps({k: v for k, v in summary.items() if k != "per_problem"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
