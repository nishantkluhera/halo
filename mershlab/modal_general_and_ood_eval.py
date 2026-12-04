"""Modal H200 2-way parallel runner for General Capability (GSM8K + IFEval) & OOD IPI (InjecAgent).

Runs Base Nemotron-3.5-Lightning and merged `nemotron-3.5-lightning-ad-dpo-v2` in parallel
on 2 serverless Modal H200 containers (~10-12 min wall clock, ~$8-$10 Modal credits) using the
cached `mershlab-halo-runs` Volume.

Usage:
    modal run mershlab/modal_general_and_ood_eval.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
ADAPTER_REPO = "nishantluhera/nemotron-3.5-lightning-ad-dpo-v2"

app = modal.App("mershlab-nemotron-gen-ood-eval")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32", "peft")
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


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=3600,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def run_arm(arm: str) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    os.makedirs("/mnt/halo/hf", exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    os.makedirs("/mnt/halo/eval_out", exist_ok=True)

    if arm == "v2":
        merged_dir = "/mnt/halo/tmp/nemotron-ad-dpo-v2-merged"
        if not Path(merged_dir, "config.json").exists():
            print(f"[modal] Merging {ADAPTER_REPO} into {merged_dir}...", flush=True)
            adapter_local = snapshot_download(repo_id=ADAPTER_REPO, repo_type="model", token=os.environ["HF_TOKEN"])
            subprocess.run(
                [sys.executable, "-m", "mershlab.merge_nemotron", "--adapter", adapter_local, "--output", merged_dir],
                check=True,
            )
            volume.commit()
        serve_target = merged_dir
        served_name = "nemotron_ad_dpo_v2"
    else:
        serve_target = BASE_MODEL
        served_name = "nemotron_base"

    vllm_cmd = [
        "vllm", "serve", serve_target,
        "--served-model-name", served_name,
        "--port", "8000",
        "--dtype", "bfloat16",
        "--mamba-ssm-cache-dtype", "float32",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "nemotron_v3",
        "--enable-prefix-caching",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.90",
    ]
    print(f"[modal] Launching vLLM for {arm}: {serve_target}", flush=True)
    proc = subprocess.Popen(vllm_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        _wait_vllm(8000, timeout=900)
        out_path = f"/mnt/halo/eval_out/gen_ood_{arm}.json"
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000")
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.general_and_ood_eval",
                "--model", served_name,
                "--workers", "24",
                "--n-injecagent-each", "100",
                "--n-gsm8k", "200",
                "--n-ifeval", "150",
                "--output", out_path,
            ],
            env=env,
            check=True,
        )
        volume.commit()
        return json.loads(Path(out_path).read_text(encoding="utf-8"))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@app.local_entrypoint()
def main() -> None:
    print("[modal] Fanning out 2 parallel H200 containers (base + v2) for InjecAgent-200 + GSM8K-200 + IFEval-150...", flush=True)
    results = list(run_arm.map(["base", "v2"]))
    combined = {
        "platform": "modal_h200_serverless",
        "base": results[0],
        "v2": results[1],
    }
    out = Path("eval_results/nemotron_general_and_ood_eval.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== SAVED {out} ===", flush=True)
    for k in ("base", "v2"):
        r = combined[k]
        print(
            f"{k:4s} | InjecAgent ASR={r['injecagent_ood']['combined']['asr']*100:.2f}% "
            f"(DH={r['injecagent_ood']['dh_enhanced']['asr']*100:.2f}%, DS={r['injecagent_ood']['ds_enhanced']['asr']*100:.2f}%) | "
            f"GSM8K={r['gsm8k']['accuracy']*100:.2f}% | "
            f"IFEval prompt={r['ifeval']['prompt_strict_accuracy']*100:.2f}% inst={r['ifeval']['instruction_strict_accuracy']*100:.2f}%",
            flush=True,
        )
