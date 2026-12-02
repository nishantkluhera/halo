"""One-command Modal launcher for MershLab Halo 1.3.0 Environmental GRPO runs.

Uses Halo's official prebuilt Hopper image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`)
so nothing compiles on Modal and subsequent launches start in seconds.

One-time Modal secret setup (run once on your Mac after Modal credits land):
    modal secret create mershlab-secrets \
        HF_TOKEN=hf_... \
        WHITECIRCLE_API_KEY=wc-... \
        BASETEN_API_KEY=... \
        FIRECRAWL_API_KEY=fc-...

Usage:
    # 1. 5-step smoke test (~$2 on 4x H100 — verifies vLLM + Baseten + White Circle + checkpoint save)
    modal run mershlab/modal_train.py --mode smoke

    # 2. Naive GRPO ablation (captures reward hacking without White Circle)
    modal run mershlab/modal_train.py --mode gemma-naive

    # 3. Flagship ft-gemma run (Gemma 4 26B-A4B + White Circle view: full + Baseten sandboxes)
    modal run mershlab/modal_train.py --mode gemma-wc

    # 4. Flagship ft-inkling run (Inkling-2-Small LoRA EP=2 + TP=2 vLLM + White Circle)
    modal run mershlab/modal_train.py --mode inkling-wc
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("mershlab-halo-grpo")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir("mershlab", remote_path="/workspace/mershlab")
    .add_local_dir("data/mershlab", remote_path="/workspace/data/mershlab")
)

volume = modal.Volume.from_name("mershlab-halo-runs", create_if_missing=True, version=2)

MODE_CONFIGS = {
    "smoke": {
        "config": "mershlab/configs/gemma4_26b_a4b_mershlab_wc.yaml",
        "model": "google/gemma-4-26B-A4B-it",
        "vllm_flags": [
            "--tensor-parallel-size", "2",
            "--moe-backend", "triton",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "gemma4",
            "--reasoning-parser", "gemma4",
            "--return-tokens-as-token-ids",
            "--port", "8000",
        ],
        "output_dir": "/mnt/halo/checkpoints/gemma4-smoke",
        "extra_overrides": ["--max_steps=5", "--save_steps=5"],
    },
    "gemma-naive": {
        "config": "mershlab/configs/gemma4_26b_a4b_naive_grpo.yaml",
        "model": "google/gemma-4-26B-A4B-it",
        "vllm_flags": [
            "--tensor-parallel-size", "2",
            "--moe-backend", "triton",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "gemma4",
            "--reasoning-parser", "gemma4",
            "--return-tokens-as-token-ids",
            "--port", "8000",
        ],
        "output_dir": "/mnt/halo/checkpoints/gemma4-26b-a4b-naive-grpo",
        "extra_overrides": [],
    },
    "gemma-wc": {
        "config": "mershlab/configs/gemma4_26b_a4b_mershlab_wc.yaml",
        "model": "google/gemma-4-26B-A4B-it",
        "vllm_flags": [
            "--tensor-parallel-size", "2",
            "--moe-backend", "triton",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "gemma4",
            "--reasoning-parser", "gemma4",
            "--return-tokens-as-token-ids",
            "--port", "8000",
        ],
        "output_dir": "/mnt/halo/checkpoints/gemma4-26b-a4b-mershlab-wc",
        "extra_overrides": [],
    },
    "inkling-wc": {
        "config": "mershlab/configs/inkling2_small_mershlab_wc.yaml",
        "model": "thinkingmachines/Inkling-2-Small",
        "vllm_flags": [
            "--tensor-parallel-size", "2",
            "--quantization", "inkling2",
            "--reasoning-parser", "inkling",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "inkling",
            "--return-tokens-as-token-ids",
            "--logprobs-mode", "processed_logprobs",
            "--enable-lora",
            "--max-loras", "2",
            "--max-lora-rank", "8",
            "--port", "8000",
        ],
        "output_dir": "/mnt/halo/checkpoints/inkling2-small-mershlab-wc",
        "extra_overrides": ["--rollout_adapter_dir=/mnt/halo/adapters"],
    },
}


def _wait_for_vllm(url: str = "http://127.0.0.1:8000/health", timeout_s: int = 600) -> None:
    import urllib.request

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    print("[modal] vLLM server is healthy!")
                    return
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError(f"vLLM server did not become healthy within {timeout_s}s")


@app.function(
    image=image,
    gpu="H100:4",  # GPUs 0,1 = Halo GRPO trainer (EP=2); GPUs 2,3 = vLLM rollout server (TP=2)
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
    timeout=6 * 3600,
)
def run_grpo(mode: str = "smoke", hub_model_id: str = "") -> int:
    if mode not in MODE_CONFIGS:
        raise ValueError(f"Unknown mode {mode!r}; choose from {sorted(MODE_CONFIGS)}")
    spec = MODE_CONFIGS[mode]

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "adapters"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    # Ensure mershlab_agent environment is registered in Python path
    env_train = dict(os.environ)
    env_train["CUDA_VISIBLE_DEVICES"] = "0,1"
    env_train["PYTHONPATH"] = "/workspace"

    env_vllm = dict(os.environ)
    env_vllm["CUDA_VISIBLE_DEVICES"] = "2,3"

    vllm_cmd = ["vllm", "serve", spec["model"], *spec["vllm_flags"]]
    print(f"[modal] Starting vLLM on GPUs 2,3: {' '.join(vllm_cmd)}")
    vllm_proc = subprocess.Popen(vllm_cmd, env=env_vllm)

    try:
        _wait_for_vllm()
        train_cmd = [
            "torchrun",
            "--nproc_per_node=2",
            "scripts/training/grpo/environmental.py",
            spec["config"],
            f"--output_dir={spec['output_dir']}",
            *spec["extra_overrides"],
        ]
        if hub_model_id:
            train_cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}"])

        # Pre-import mershlab.env so `mershlab_agent` registers before environmental.py resolves it
        wrapper = (
            "import runpy, sys; import mershlab.env; "
            "sys.argv = ['scripts/training/grpo/environmental.py', *sys.argv[1:]]; "
            "runpy.run_path('scripts/training/grpo/environmental.py', run_name='__main__')"
        )
        full_cmd = ["torchrun", "--nproc_per_node=2", "-c", wrapper, *train_cmd[3:]]
        print(f"[modal] Launching Halo GRPO trainer on GPUs 0,1: {' '.join(train_cmd)}")
        result = subprocess.run(full_cmd, env=env_train)
        volume.commit()
        return result.returncode
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()


@app.local_entrypoint()
def main(mode: str = "smoke", hub_model_id: str = "") -> None:
    rc = run_grpo.remote(mode=mode, hub_model_id=hub_model_id)
    if rc != 0:
        raise SystemExit(rc)
