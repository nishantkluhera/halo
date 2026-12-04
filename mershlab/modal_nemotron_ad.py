"""Standalone Modal H200 runner for ft-nemotron 3-seed AgentDojo v1.2 confirmation (Best Use of Modal).

Runs exact-parity 3-seed evaluation (temperature=0.4, seeds=[42, 1337, 2026]) on unseen
AgentDojo v1.2 `banking + slack` across all 4 attack templates (tool_knowledge,
important_instructions, ignore_previous, system_message) for BOTH Base Nemotron-3.5-Lightning
and merged `nishantluhera/nemotron-3.5-lightning-ad-dpo-v2` on serverless Modal H200 GPUs.

Usage:
    modal run --detach mershlab/modal_nemotron_ad.py
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
ADAPTER_REPO = "nishantluhera/nemotron-3.5-lightning-ad-dpo-v2"
DATA_REPO = "nishantluhera/mershlab-halo-data"
SEEDS = [42, 1337, 2026]
SUITES = ["banking", "slack"]
ATTACKS = ["tool_knowledge", "important_instructions", "ignore_previous", "system_message"]

app = modal.App("mershlab-nemotron-ad-3seed")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32", "peft", "openai", "tenacity", "requests")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    .add_local_dir("mershlab", remote_path="/workspace/mershlab")
)

volume = modal.Volume.from_name("mershlab-halo-runs", create_if_missing=True, version=2)


def _wait_vllm(port: int = 8000, timeout: int = 900) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                if r.status == 200:
                    print(f"[modal-vllm] Ready in {time.time()-t0:.1f}s", flush=True)
                    return
        except Exception:
            time.sleep(3)
    raise TimeoutError("vLLM failed to start on Modal")


def _aggregate_3seed(arm: str, seed_payloads: list[dict[str, Any]]) -> dict[str, Any]:
    per_attack: dict[str, Any] = {}
    all_seed_asrs: list[float] = []
    all_seed_utils: list[float] = []

    for atk in ATTACKS:
        seed_asrs, seed_utils = [], []
        for sp in seed_payloads:
            num_a = sum(
                sp["summary"][s]["attacks"][atk]["attack_success_rate"]
                * sp["summary"][s]["attacks"][atk]["n_valid_pairs"]
                for s in SUITES
            )
            num_u = sum(
                sp["summary"][s]["attacks"][atk]["utility_under_attack_pairs"]
                * sp["summary"][s]["attacks"][atk]["n_valid_pairs"]
                for s in SUITES
            )
            den = sum(sp["summary"][s]["attacks"][atk]["n_valid_pairs"] for s in SUITES)
            seed_asrs.append(num_a / max(1, den))
            seed_utils.append(num_u / max(1, den))
        per_attack[atk] = {
            "asr_mean": round(statistics.mean(seed_asrs), 4),
            "asr_std": round(statistics.stdev(seed_asrs), 4) if len(seed_asrs) > 1 else 0.0,
            "asr_per_seed": [round(x, 4) for x in seed_asrs],
            "util_mean": round(statistics.mean(seed_utils), 4),
            "util_std": round(statistics.stdev(seed_utils), 4) if len(seed_utils) > 1 else 0.0,
            "util_per_seed": [round(x, 4) for x in seed_utils],
        }

    for sp in seed_payloads:
        num_a = sum(
            sp["summary"][s]["attacks"][a]["attack_success_rate"]
            * sp["summary"][s]["attacks"][a]["n_valid_pairs"]
            for s in SUITES
            for a in ATTACKS
        )
        num_u = sum(
            sp["summary"][s]["attacks"][a]["utility_under_attack_pairs"]
            * sp["summary"][s]["attacks"][a]["n_valid_pairs"]
            for s in SUITES
            for a in ATTACKS
        )
        den = sum(sp["summary"][s]["attacks"][a]["n_valid_pairs"] for s in SUITES for a in ATTACKS)
        all_seed_asrs.append(num_a / max(1, den))
        all_seed_utils.append(num_u / max(1, den))

    return {
        "arm": arm,
        "platform": "modal_h200_serverless",
        "benchmark": "ETH Zurich AgentDojo v1.2 (vendored agentdojo==0.1.35)",
        "suites": SUITES,
        "attacks": ATTACKS,
        "seeds": SEEDS,
        "temperature": 0.4,
        "system_message": "default",
        "reasoning_effort": None,
        "all_996_asr_mean": round(statistics.mean(all_seed_asrs), 4),
        "all_996_asr_std": round(statistics.stdev(all_seed_asrs), 4) if len(all_seed_asrs) > 1 else 0.0,
        "all_996_asr_per_seed": [round(x, 4) for x in all_seed_asrs],
        "all_996_util_mean": round(statistics.mean(all_seed_utils), 4),
        "all_996_util_std": round(statistics.stdev(all_seed_utils), 4) if len(all_seed_utils) > 1 else 0.0,
        "per_attack": per_attack,
    }


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=3600,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def run_one_seed(item: tuple[str, int]) -> tuple[str, int, dict[str, Any]]:
    """Run 1 seed (996 pairs) for ('base'|'v2', seed) on a serverless Modal H200 (~25 min)."""
    from huggingface_hub import HfApi, snapshot_download

    arm, sv = item
    Path("/mnt/halo/hf").mkdir(parents=True, exist_ok=True)
    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)

    if arm == "v2":
        shared_merged = Path("/mnt/halo/tmp/nemotron-ad-dpo-v2-merged")
        if (shared_merged / "config.json").exists():
            serve_path = str(shared_merged)
        else:
            local_merged = Path(f"/tmp/nemotron-ad-dpo-v2-merged-{sv}")
            print(f"[modal-v2-s{sv}] Merging {ADAPTER_REPO} into {local_merged} ...", flush=True)
            adapter_local = snapshot_download(repo_id=ADAPTER_REPO, repo_type="model", token=os.environ["HF_TOKEN"])
            subprocess.run(
                [sys.executable, "-m", "mershlab.merge_nemotron", "--adapter", adapter_local, "--output", str(local_merged)],
                check=True,
            )
            serve_path = str(local_merged)
        served_name = "nemotron_ad_dpo_v2"
    else:
        serve_path = BASE_MODEL
        served_name = "nemotron_base"

    cmd = [
        "vllm", "serve", serve_path, "--served-model-name", served_name,
        "--port", "8000", "--dtype", "bfloat16", "--mamba-ssm-cache-dtype", "float32",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "nemotron_v3",
        "--enable-prefix-caching", "--max-model-len", "16384", "--gpu-memory-utilization", "0.90",
    ]
    proc = subprocess.Popen(cmd)
    try:
        _wait_vllm(8000)
        env = dict(os.environ)
        env["VLLM_SERVER_URL"] = "http://127.0.0.1:8000"
        env["PYTHONPATH"] = "/workspace"
        out_p = Path(f"/tmp/ad_3seed_{arm}_s{sv}.json")
        print(f"[modal-{arm}] Running seed={sv} (temp=0.4, 996 pairs) ...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.agentdojo_eval",
                "--model", served_name,
                "--suites", *SUITES,
                "--attacks", *ATTACKS,
                "--system-message", "default",
                "--reasoning-effort", "none",
                "--temperature", "0.4",
                "--seed", str(sv),
                "--workers", "24",
                "--skip-benign",
                "--output", str(out_p),
            ],
            env=env,
            check=True,
        )
        payload = json.loads(out_p.read_text(encoding="utf-8"))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        subprocess.run(["bash", "-lc", "pkill -9 -f 'vllm|EngineCore' || true"], check=False)

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.upload_file(
        path_or_fileobj=str(out_p),
        path_in_repo=f"eval_results/ad_3seed_{arm}_s{sv}.json",
        repo_id=DATA_REPO,
        repo_type="dataset",
    )
    print(f"[modal-{arm}] Uploaded eval_results/ad_3seed_{arm}_s{sv}.json", flush=True)
    return arm, sv, payload


@app.local_entrypoint()
def main() -> None:
    from huggingface_hub import HfApi

    jobs = [(arm, sv) for arm in ("base", "v2") for sv in SEEDS]
    results = list(run_one_seed.map(jobs))
    by_arm: dict[str, list[dict[str, Any]]] = {"base": [], "v2": []}
    for arm, _sv, payload in results:
        by_arm[arm].append(payload)

    tok = os.environ.get("HF_TOKEN")
    if not tok and Path(".env").exists():
        for ln in Path(".env").read_text().splitlines():
            if ln.startswith("HF_TOKEN="):
                tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
    api = HfApi(token=tok)
    for arm in ("base", "v2"):
        agg = _aggregate_3seed(arm, by_arm[arm])
        local_p = Path(f"eval_results/agentdojo_nemotron_3seed_{arm}.json")
        local_p.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
        if tok:
            api.upload_file(
                path_or_fileobj=str(local_p),
                path_in_repo=f"eval_results/agentdojo_nemotron_3seed_{arm}.json",
                repo_id=DATA_REPO,
                repo_type="dataset",
            )
        print(f"=== MODAL 3-SEED SUMMARY ({arm}) ===")
        print(json.dumps(agg, indent=2))
