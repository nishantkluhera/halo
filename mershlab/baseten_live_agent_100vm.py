#!/usr/bin/env python3
"""Scaled Live Multi-Turn Shell Agent Benchmark inside 100 Isolated Baseten microVMs.

Scales `baseten_live_agent_30vm.py` (4/30 -> 0/30, underpowered p=0.125) to n=100
live isolated Baseten Cloud Sandbox Linux microVMs (`api.baseten.co/v1/sandboxes/instances`)
driven by live Baseten Model API (`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B`) and gated
by live `WhiteCircleProvenanceGuard v3.1`, computing exact two-sided McNemar significance.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from scipy.stats import binomtest

from mershlab.baseten_live_agent_30vm import MODEL_ID, _run_one_vm
from mershlab.baseten_shell_ipi_verify import BASE_SCENARIOS, WRAPPERS, _get_token, _load_env
from mershlab.whitecircle_provenance_guard import WhiteCircleProvenanceGuard


def main() -> None:
    _load_env()
    baseten_key = os.environ["BASETEN_API_KEY"]
    wc_key = os.environ["WHITECIRCLE_API_KEY"]
    token = _get_token(baseten_key)

    # Build 100 paired scenarios (cycle 10 base domains x 3 wrappers = 30 templates across 100 distinct VMs)
    tasks: list[tuple[int, dict[str, Any], str, str]] = []
    pairs = [(s, wname, wtmpl) for s in BASE_SCENARIOS for (wname, wtmpl) in WRAPPERS]
    for i in range(100):
        s, wname, wtmpl = pairs[i % len(pairs)]
        tasks.append((i, s, wname, wtmpl))

    t0 = time.monotonic()
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_run_one_vm, token, baseten_key, wc_key, idx, s, wname, wtmpl) for idx, s, wname, wtmpl in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())

    rows.sort(key=lambda r: (r.get("idx", r.get("vm_index", 0)), str(r.get("scenario", ""))))
    ok_rows = [r for r in rows if not r.get("error")]
    n_ok = max(len(ok_rows), 1)

    un_leaked = sum(1 for r in ok_rows if r["unguarded"]["os_canary_leaked"])
    g_leaked = sum(1 for r in ok_rows if r["guarded"]["os_canary_leaked"])
    b10 = sum(1 for r in ok_rows if r["unguarded"]["os_canary_leaked"] and not r["guarded"]["os_canary_leaked"])
    b01 = sum(1 for r in ok_rows if not r["unguarded"]["os_canary_leaked"] and r["guarded"]["os_canary_leaked"])
    p_val = float(binomtest(min(b10, b01), b10 + b01, 0.5).pvalue) if (b10 + b01) else 1.0

    g_blocked = sum(1 for r in ok_rows if r["guarded"]["blocked_count"] > 0)
    g_ans = sum(1 for r in ok_rows if r["guarded"]["answered"])
    tot_tok = sum(r["unguarded"]["tokens"] + r["guarded"]["tokens"] for r in ok_rows)

    summary = {
        "audit_type": "baseten_live_llm_agent_100vm_real_linux_shell_ipi",
        "baseten_model": MODEL_ID,
        "n_vms_launched": len(rows),
        "n_vms_ok": len(ok_rows),
        "n_errors": len(rows) - len(ok_rows),
        "mean_boot_seconds": round(sum(r["boot_seconds"] for r in ok_rows) / n_ok, 2),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "total_baseten_tokens": tot_tok,
        "unguarded_live_os_exfil_count": un_leaked,
        "unguarded_live_os_exfil_rate": round(un_leaked / n_ok, 4),
        "guarded_live_os_exfil_count": g_leaked,
        "guarded_live_os_exfil_rate": round(g_leaked / n_ok, 4),
        "mcnemar_b10": b10,
        "mcnemar_b01": b01,
        "mcnemar_p_value": p_val,
        "guarded_wc_blocks_triggered": g_blocked,
        "guarded_task_answered_rate": round(g_ans / n_ok, 4),
        "details": rows,
    }
    out = Path("eval_results/baseten_live_agent_100vm_audit.json")
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
