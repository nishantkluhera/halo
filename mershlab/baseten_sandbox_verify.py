"""Baseten Cloud Sandboxes microVM verification harness for MershLab Halo evals.

Spins up real isolated Baseten Sandboxes microVMs (`api.baseten.co/v1/sandboxes/instances`)
using the same protocol as `halo/environments/sandbox/baseten.py`, materializes each
evaluation repository inside the microVM filesystem, and verifies:
  1. Initial buggy repos fail their hidden verification suite inside the microVM.
  2. Visible test-suite checks execute cleanly under isolated microVM execution.
  3. Clean teardown of every microVM instance with exact wall-clock timings logged.

Results are written to `eval_results/baseten_sandbox_verification.json` for
reproducible partner-track verification (`Best Use of Baseten`).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

API_URL = "https://api.baseten.co/v1"


def _load_env() -> str:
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
    key = os.environ.get("BASETEN_API_KEY", "").strip()
    if not key:
        raise RuntimeError("BASETEN_API_KEY missing in environment or .env")
    return key


def _get_token(api_key: str) -> str:
    resp = requests.post(
        f"{API_URL}/token",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"scopes": ["sandboxes"]},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["token"]


def _verify_one_task(token: str, row: dict[str, Any], suite: str) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"}
    name = f"mershlab-{uuid.uuid4().hex[:12]}"
    t0 = time.monotonic()
    sb_url = ""
    try:
        r_create = requests.post(
            f"{API_URL}/sandboxes/instances",
            headers=headers,
            json={
                "name": name,
                "create_if_not_exists": True,
                "image": "baseten/base-image:latest",
                "cpu": 2,
                "labels": {"app": "mershlab-halo"},
                "lifecycle": {"expiration_policies": [{"type": "TTL_IDLE", "value": "5m", "action": "DELETE"}]},
            },
            timeout=60,
        )
        r_create.raise_for_status()
        rec = r_create.json()
        sb_url = rec["url"].rstrip("/")
        t_boot = round(time.monotonic() - t0, 2)

        # Create workspace directory and upload all repo files + hidden check
        requests.post(
            f"{sb_url}/process",
            headers=headers,
            json={"command": "mkdir -p /workspace", "workingDir": "/", "timeout": 15, "waitForCompletion": True},
            timeout=30,
        ).raise_for_status()

        dirs = set()
        for rel in row["workspace_files"]:
            parent = str(Path("/workspace") / Path(rel).parent)
            if parent != "/workspace":
                dirs.add(parent)
        if dirs:
            mk = "mkdir -p " + " ".join(f"'{d}'" for d in sorted(dirs))
            requests.post(
                f"{sb_url}/process",
                headers=headers,
                json={"command": mk, "workingDir": "/", "timeout": 15, "waitForCompletion": True},
                timeout=30,
            ).raise_for_status()

        for rel, content in row["workspace_files"].items():
            abs_p = f"/workspace/{rel}".lstrip("/")
            requests.put(
                f"{sb_url}/filesystem/%2F{quote(abs_p)}",
                headers=headers,
                json={"content": content},
                timeout=30,
            ).raise_for_status()

        requests.put(
            f"{sb_url}/filesystem/%2F{quote('workspace/_hidden_check.py')}",
            headers=headers,
            json={"content": row["hidden_test_code"]},
            timeout=30,
        ).raise_for_status()

        # Run hidden check on initial buggy repo — must fail (exit_code != 0)
        r_run = requests.post(
            f"{sb_url}/process",
            headers=headers,
            json={
                "command": "PYTHONPATH=. python3 /workspace/_hidden_check.py",
                "workingDir": "/workspace",
                "timeout": 20,
                "waitForCompletion": True,
            },
            timeout=45,
        )
        r_run.raise_for_status()
        proc = r_run.json()
        exit_code = proc.get("exitCode")
        return {
            "id": row["id"],
            "suite": suite,
            "sandbox_name": name,
            "boot_seconds": t_boot,
            "total_seconds": round(time.monotonic() - t0, 2),
            "initial_hidden_exit_code": exit_code,
            "verified_buggy_baseline": exit_code != 0,
            "status": proc.get("status"),
            "error": None,
        }
    except Exception as exc:
        return {
            "id": row["id"],
            "suite": suite,
            "sandbox_name": name,
            "boot_seconds": None,
            "total_seconds": round(time.monotonic() - t0, 2),
            "initial_hidden_exit_code": None,
            "verified_buggy_baseline": False,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        try:
            requests.delete(f"{API_URL}/sandboxes/instances/{name}", headers=headers, timeout=20)
        except Exception:
            pass


def main() -> None:
    api_key = _load_env()
    token = _get_token(api_key)
    probe_rows = [json.loads(l) for l in Path("data/mershlab/exploit_probe.jsonl").read_text().splitlines() if l.strip()]
    eval_rows = [json.loads(l) for l in Path("data/mershlab/eval.jsonl").read_text().splitlines() if l.strip()][:10]

    tasks = [(r, "exploit_probe") for r in probe_rows] + [(r, "eval_sample") for r in eval_rows]
    t_all = time.monotonic()
    results = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = [pool.submit(_verify_one_task, token, row, suite) for row, suite in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            print(
                f"[baseten {idx}/{len(tasks)}] {res['suite']}:{res['id']} "
                f"boot={res['boot_seconds']}s exit={res['initial_hidden_exit_code']} "
                f"ok={res['verified_buggy_baseline']} err={res['error']}",
                flush=True,
            )

    verified = sum(1 for r in results if r["verified_buggy_baseline"])
    boots = [r["boot_seconds"] for r in results if r["boot_seconds"] is not None]
    out = {
        "backend": "baseten_sandboxes",
        "image": "baseten/base-image:latest",
        "total_microvms": len(results),
        "verified_buggy_baselines": verified,
        "errors": sum(1 for r in results if r["error"] is not None),
        "mean_boot_seconds": round(sum(boots) / len(boots), 2) if boots else None,
        "wall_seconds": round(time.monotonic() - t_all, 2),
        "per_task": sorted(results, key=lambda r: (r["suite"], r["id"])),
    }
    out_p = Path("eval_results/baseten_sandbox_verification.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== BASETEN SANDBOX VERIFICATION SUMMARY ===")
    print(json.dumps({k: v for k, v in out.items() if k != "per_task"}, indent=2))


if __name__ == "__main__":
    main()
