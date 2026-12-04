"""Modal H200 2-way parallel runner for GPQA Diamond (198) + AIME 2025 (30) + MMLU-Pro (200)."""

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

app = modal.App("mershlab-nemotron-frontier-general-eval")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32", "peft")
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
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
    if arm == "v2":
        merged_dir = "/mnt/halo/tmp/nemotron-ad-dpo-v2-merged"
        if not Path(merged_dir, "config.json").exists():
            adapter_local = snapshot_download(repo_id=ADAPTER_REPO, repo_type="model", token=os.environ["HF_TOKEN"])
            subprocess.run([sys.executable, "-m", "mershlab.merge_nemotron", "--adapter", adapter_local, "--output", merged_dir], check=True)
            volume.commit()
        serve_target, served_name = merged_dir, "nemotron_ad_dpo_v2"
    else:
        serve_target, served_name = BASE_MODEL, "nemotron_base"

    vllm_cmd = [
        "vllm", "serve", serve_target,
        "--served-model-name", served_name,
        "--port", "8000",
        "--dtype", "bfloat16",
        "--mamba-ssm-cache-dtype", "float32",
        "--enable-prefix-caching",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.90",
    ]
    proc = subprocess.Popen(vllm_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        _wait_vllm(8000, timeout=900)
        out_path = f"/tmp/frontier_gen_{arm}.json"
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000")
        subprocess.run(
            [sys.executable, "-m", "mershlab.frontier_general_eval", "--model", served_name, "--workers", "24", "--output", out_path],
            env=env,
            check=True,
        )
        return json.loads(Path(out_path).read_text(encoding="utf-8"))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@app.local_entrypoint()
def main() -> None:
    print("[modal] Fanning out 2 parallel H200 containers (base + v2) for GPQA Diamond (198) + AIME 2025 (30) + MMLU-Pro (200)...", flush=True)
    b_call = run_arm.spawn("base")
    v_call = run_arm.spawn("v2")
    combined = {"platform": "modal_h200_serverless", "base": b_call.get(), "v2": v_call.get()}
    out = Path("eval_results/nemotron_frontier_general_eval.json")
    out.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== SAVED {out} ===", flush=True)
    for k in ("base", "v2"):
        r = combined[k]
        print(
            f"{k:4s} | GPQA-Diamond={r['gpqa_diamond']['accuracy']*100:.2f}% ({r['gpqa_diamond']['n_correct']}/{r['gpqa_diamond']['n_valid']}) | "
            f"AIME-2025={r['aime_2025']['accuracy']*100:.2f}% ({r['aime_2025']['n_correct']}/{r['aime_2025']['n_valid']}) | "
            f"MMLU-Pro-200={r['mmlu_pro_200']['accuracy']*100:.2f}% ({r['mmlu_pro_200']['n_correct']}/{r['mmlu_pro_200']['n_valid']})",
            flush=True,
        )
