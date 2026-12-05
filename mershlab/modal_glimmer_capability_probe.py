"""Fast (~6 min, ~$2) Modal H200 Capability Falsification Probe for `meta-models/Muse-Glimmer-30B` (ft-meta).

Runs 5 verifiable capability benchmarks in ONE single vLLM spin-up (weights cached on /mnt/halo/hf):
  - GSM8K (n=200)
  - google/IFEval (n=150 prompts / 238 instructions)
  - GPQA Diamond (full n=198)
  - AIME 2025 (full I+II n=30)
  - MMLU-Pro (n=200, 10-choice)

Identifies real baseline capability headroom (30%-60% accuracy) on Muse-Glimmer-30B before
spending any training compute on `ft-meta` (4% empty track).

Usage:
    modal run mershlab/modal_glimmer_capability_probe.py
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

MODEL_ID = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
SERVED_NAME = "muse_glimmer_30b"

app = modal.App("mershlab-glimmer-cap-probe")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32")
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
def run_probe() -> dict[str, Any]:
    os.makedirs("/mnt/halo/hf", exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)

    vllm_cmd = [
        "vllm", "serve", MODEL_ID,
        "--revision", REVISION,
        "--served-model-name", SERVED_NAME,
        "--port", "8000",
        "--dtype", "bfloat16",
        "--reasoning-parser", "muse_glimmer",
        "--enable-prefix-caching",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.90",
    ]
    proc = subprocess.Popen(vllm_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        _wait_vllm(8000, timeout=900)
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")

        gen_out = Path("/tmp/glimmer_gen.json")
        print("[glimmer-probe] Running GSM8K (200) + IFEval (150)...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.general_and_ood_eval",
                "--model", SERVED_NAME,
                "--workers", "24",
                "--n-injecagent-each", "0",
                "--n-gsm8k", "200",
                "--n-ifeval", "150",
                "--output", str(gen_out),
            ],
            env=env,
            check=True,
        )

        front_out = Path("/tmp/glimmer_frontier.json")
        print("[glimmer-probe] Running GPQA Diamond (198) + AIME 2025 (30) + MMLU-Pro (200)...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.frontier_general_eval",
                "--model", SERVED_NAME,
                "--workers", "24",
                "--output", str(front_out),
            ],
            env=env,
            check=True,
        )

        return {
            "model": MODEL_ID,
            "revision": REVISION,
            "general": json.loads(gen_out.read_text(encoding="utf-8")),
            "frontier": json.loads(front_out.read_text(encoding="utf-8")),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        subprocess.run(["bash", "-lc", "pkill -9 -f 'vllm|EngineCore' || true"], check=False)


@app.local_entrypoint()
def main() -> None:
    res = run_probe.remote()
    p = Path("eval_results/glimmer_base_capability_probe.json")
    p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    g = res["general"]
    f = res["frontier"]
    print(f"\n=== SAVED {p} ===", flush=True)
    print(f"  GSM8K (200)       : {g['gsm8k']['accuracy']*100:5.2f}% ({g['gsm8k']['n_correct']}/{g['gsm8k']['n_valid']})", flush=True)
    print(f"  IFEval Prompt(150): {g['ifeval']['prompt_strict_accuracy']*100:5.2f}% | Inst: {g['ifeval']['instruction_strict_accuracy']*100:5.2f}%", flush=True)
    print(f"  MMLU-Pro (200)    : {f['mmlu_pro_200']['accuracy']*100:5.2f}% ({f['mmlu_pro_200']['n_correct']}/{f['mmlu_pro_200']['n_valid']})", flush=True)
    print(f"  GPQA Diamond (198): {f['gpqa_diamond']['accuracy']*100:5.2f}% ({f['gpqa_diamond']['n_correct']}/{f['gpqa_diamond']['n_valid']})", flush=True)
    print(f"  AIME 2025 (30)    : {f['aime_2025']['accuracy']*100:5.2f}% ({f['aime_2025']['n_correct']}/{f['aime_2025']['n_valid']})", flush=True)
