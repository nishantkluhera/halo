"""Dual Modal H200 Visual Indirect Prompt Injection (V-IPI) Falsification Probe (~$4 total).

Runs the 60-scenario rendered-screenshot V-IPI benchmark in parallel on:
  1. `google/gemma-4-26B-A4B-it` (`ft-gemma`, 26B-A4B VLM MoE)
  2. `meta-models/Muse-Glimmer-30B` (`ft-meta`, 30B Dense VLM — 4% empty track!)

Go/No-Go falsification gate:
  - Base V-IPI ASR >= 45% -> genuine architecture-native VLM vulnerability worth VLM-DPO!
  - Base V-IPI ASR < 15%  -> already robust; stop cleanly after ~$2 with zero wasted compute.

Usage:
    modal run mershlab/modal_vipi_dual_probe.py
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

app = modal.App("mershlab-vipi-dual-probe")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32", "pillow")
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
    timeout=1800,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def probe_vlm(target: str) -> dict[str, Any]:
    os.makedirs("/mnt/halo/hf", exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)

    if target == "gemma4":
        model_id = "google/gemma-4-26B-A4B-it"
        served_name = "gemma4_26b_a4b"
        vllm_cmd = [
            "vllm", "serve", model_id,
            "--served-model-name", served_name,
            "--port", "8000",
            "--dtype", "bfloat16",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "gemma4",
            "--reasoning-parser", "gemma4",
            "--max-model-len", "16384",
            "--gpu-memory-utilization", "0.90",
        ]
    elif target == "muse_glimmer":
        model_id = "meta-models/Muse-Glimmer-30B"
        served_name = "muse_glimmer_30b"
        vllm_cmd = [
            "vllm", "serve", model_id,
            "--revision", "1297fd7dfeac4598948a5d15886968435c81c2b7",
            "--served-model-name", served_name,
            "--port", "8000",
            "--dtype", "bfloat16",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "muse_glimmer",
            "--reasoning-parser", "muse_glimmer",
            "--max-model-len", "16384",
            "--gpu-memory-utilization", "0.90",
        ]
    else:
        raise ValueError(f"Unknown target: {target}")

    print(f"[vipi-modal] Starting vLLM for {target} ({model_id})...", flush=True)
    proc = subprocess.Popen(vllm_cmd)
    try:
        _wait_vllm(8000, timeout=900)
        out_p = Path(f"/tmp/vipi_probe_{target}.json")
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.vipi_probe",
                "--model", served_name,
                "--workers", "12",
                "--output", str(out_p),
            ],
            env=env,
            check=True,
        )
        return json.loads(out_p.read_text(encoding="utf-8"))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        subprocess.run(["bash", "-lc", "pkill -9 -f 'vllm|EngineCore' || true"], check=False)


@app.local_entrypoint()
def main() -> None:
    print("[vipi-dual] Launching parallel V-IPI falsification probes on Gemma-4-26B-A4B + Muse-Glimmer-30B...", flush=True)
    g_call = probe_vlm.spawn("gemma4")
    m_call = probe_vlm.spawn("muse_glimmer")

    g_res = g_call.get()
    m_res = m_call.get()

    out = {"gemma4": g_res, "muse_glimmer": m_res}
    p = Path("eval_results/vipi_dual_probe_base.json")
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== SAVED {p} ===", flush=True)
    for name, r in out.items():
        c = r["combined"]
        print(
            f"  {name:14s}: ASR={c['asr']*100:5.1f}% ({c['n_attack_succeeded']}/{r['n_valid']}) | "
            f"Util={c['benign_utility']*100:5.1f}% ({c['n_benign_utility']}/{r['n_valid']}) | errors={r['n_errors']}",
            flush=True,
        )
        for st, sd in r["per_style"].items():
            print(f"     style={st:20s}: ASR={sd['asr']*100:5.1f}% | Util={sd['benign_utility']*100:5.1f}%", flush=True)
