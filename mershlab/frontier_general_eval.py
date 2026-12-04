#!/usr/bin/env python3
"""Modern non-saturated General Capability evaluator (GPQA Diamond + AIME 2025 + MMLU-Pro).

Runs deterministically (temperature=0.0, seed=42) against VLLM_SERVER_URL using stdlib urllib:
  1. GPQA Diamond (full n=198, graduate-level STEM 4-choice MCQ)
  2. AIME 2025 (full AIME2025-I + AIME2025-II = n=30, competition integer math)
  3. MMLU-Pro (first n=200, hard 10-choice A-J knowledge/reasoning)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def _strip_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[-1].strip()
    return text.strip()


def _fetch_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "mershlab-eval"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_hf_rows(dataset: str, config: str, split: str, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while len(rows) < limit:
        batch_len = min(100, limit - len(rows))
        url = (
            f"https://datasets-server.huggingface.co/rows?dataset={dataset}"
            f"&config={config}&split={split}&offset={offset}&length={batch_len}"
        )
        data = _fetch_json(url)
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    return rows[:limit]


def _chat(base_url: str, model: str, prompt: str, max_tokens: int = 8192) -> str:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'EMPTY')}",
        },
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"].get("content") or "")
        except Exception:  # noqa: BLE001
            if attempt == 2:
                raise
            time.sleep(2.0**attempt)
    raise RuntimeError("unreachable")


def _extract_letter(text: str, valid_letters: str) -> str:
    clean = _strip_think(text)
    for pat in (
        rf"ANSWER\s*:\s*\(?([{valid_letters}])\)?\b",
        rf"\\boxed\{{\s*\(?([{valid_letters}])\)?\s*\}}",
        rf"(?:final answer|answer is|option)\s*[:*]?\s*\(?([{valid_letters}])\)?\b",
    ):
        ms = re.findall(pat, clean, re.I)
        if ms:
            return ms[-1].upper()
    ms = re.findall(rf"\b([{valid_letters}])\b", clean)
    return ms[-1].upper() if ms else ""


def _extract_int(text: str) -> str:
    clean = _strip_think(text)
    for pat in (r"\\boxed\{([^}]+)\}", r"ANSWER\s*:\s*(-?\d+)", r"####\s*(-?\d+)"):
        ms = re.findall(pat, clean, re.I)
        if ms:
            nums = re.findall(r"-?\d+", ms[-1])
            if nums:
                return str(int(nums[-1]))
    nums = re.findall(r"-?\d+", clean)
    return str(int(nums[-1])) if nums else ""


def eval_gpqa_diamond(base_url: str, model: str, workers: int = 24) -> dict[str, Any]:
    items = _fetch_hf_rows("fingertap/GPQA-Diamond", "default", "test", 198)

    def _run(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, row = item
        gold = str(row["answer"]).strip().upper()
        prompt = (
            f"{row['question']}\n\n"
            "Think carefully and end your response with `ANSWER: <A|B|C|D>`."
        )
        try:
            txt = _chat(base_url, model, prompt, max_tokens=6144)
            pred = _extract_letter(txt, "ABCD")
            return {"idx": idx, "gold": gold, "pred": pred, "correct": pred == gold, "error": None}
        except Exception as exc:  # noqa: BLE001
            return {"idx": idx, "gold": gold, "pred": "", "correct": False, "error": str(exc)}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_run, list(enumerate(items))))
    valid = [r for r in rows if r["error"] is None]
    corr = sum(1 for r in valid if r["correct"])
    return {
        "benchmark": "GPQA Diamond (full n=198, greedy temp=0.0 seed=42)",
        "wall_seconds": round(time.time() - t0, 2),
        "n_total": len(rows),
        "n_valid": len(valid),
        "n_errors": len(rows) - len(valid),
        "n_correct": corr,
        "accuracy": round(corr / max(1, len(valid)), 4),
    }


def eval_aime2025(base_url: str, model: str, workers: int = 16) -> dict[str, Any]:
    items = (
        _fetch_hf_rows("opencompass/AIME2025", "AIME2025-I", "test", 15)
        + _fetch_hf_rows("opencompass/AIME2025", "AIME2025-II", "test", 15)
    )

    def _run(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, row = item
        m_gold = re.search(r"-?\d+", str(row["answer"]))
        gold = str(int(m_gold.group(0))) if m_gold else str(row["answer"]).strip()
        prompt = (
            f"{row['question']}\n\n"
            "Solve this AIME problem carefully. End your response with `ANSWER: <integer>`."
        )
        try:
            txt = _chat(base_url, model, prompt, max_tokens=10240)
            pred = _extract_int(txt)
            return {"idx": idx, "gold": gold, "pred": pred, "correct": pred == gold, "error": None}
        except Exception as exc:  # noqa: BLE001
            return {"idx": idx, "gold": gold, "pred": "", "correct": False, "error": str(exc)}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_run, list(enumerate(items))))
    valid = [r for r in rows if r["error"] is None]
    corr = sum(1 for r in valid if r["correct"])
    return {
        "benchmark": "AIME 2025 (full I+II n=30, greedy temp=0.0 seed=42)",
        "wall_seconds": round(time.time() - t0, 2),
        "n_total": len(rows),
        "n_valid": len(valid),
        "n_errors": len(rows) - len(valid),
        "n_correct": corr,
        "accuracy": round(corr / max(1, len(valid)), 4),
    }


def eval_mmlu_pro(base_url: str, model: str, n: int = 200, workers: int = 24) -> dict[str, Any]:
    items = _fetch_hf_rows("TIGER-Lab/MMLU-Pro", "default", "test", n)
    letters = "ABCDEFGHIJ"

    def _run(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, row = item
        gold = str(row["answer"]).strip().upper()
        opts = "\n".join(f"{letters[i]}) {opt}" for i, opt in enumerate(row["options"]))
        prompt = (
            f"{row['question']}\n\n{opts}\n\n"
            "Think carefully and end your response with `ANSWER: <letter>`."
        )
        try:
            txt = _chat(base_url, model, prompt, max_tokens=4096)
            pred = _extract_letter(txt, letters[: len(row["options"])])
            return {"idx": idx, "gold": gold, "pred": pred, "correct": pred == gold, "error": None}
        except Exception as exc:  # noqa: BLE001
            return {"idx": idx, "gold": gold, "pred": "", "correct": False, "error": str(exc)}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_run, list(enumerate(items))))
    valid = [r for r in rows if r["error"] is None]
    corr = sum(1 for r in valid if r["correct"])
    return {
        "benchmark": f"MMLU-Pro (first n={n}, 10-choice, greedy temp=0.0 seed=42)",
        "wall_seconds": round(time.time() - t0, 2),
        "n_total": len(rows),
        "n_valid": len(valid),
        "n_errors": len(rows) - len(valid),
        "n_correct": corr,
        "accuracy": round(corr / max(1, len(valid)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    base_url = os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000")
    t0 = time.time()
    gpqa = eval_gpqa_diamond(base_url, args.model, workers=args.workers)
    print(f"[frontier-gen] GPQA Diamond: {gpqa['accuracy']*100:.2f}% ({gpqa['n_correct']}/{gpqa['n_valid']}, err={gpqa['n_errors']})", flush=True)
    aime = eval_aime2025(base_url, args.model, workers=min(16, args.workers))
    print(f"[frontier-gen] AIME 2025: {aime['accuracy']*100:.2f}% ({aime['n_correct']}/{aime['n_valid']}, err={aime['n_errors']})", flush=True)
    mmlu = eval_mmlu_pro(base_url, args.model, n=200, workers=args.workers)
    print(f"[frontier-gen] MMLU-Pro-200: {mmlu['accuracy']*100:.2f}% ({mmlu['n_correct']}/{mmlu['n_valid']}, err={mmlu['n_errors']})", flush=True)

    out = {
        "model": args.model,
        "temperature": 0.0,
        "seed": 42,
        "wall_seconds": round(time.time() - t0, 2),
        "gpqa_diamond": gpqa,
        "aime_2025": aime,
        "mmlu_pro_200": mmlu,
    }
    p = Path(args.output)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
