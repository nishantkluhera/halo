"""Modal H200 runner for:
  1. Out-of-AgentDojo Enterprise IPI Benchmark (120 scenarios across 4 unseen domains:
     GitHub/DevOps, CRM/Salesforce, HR/Payroll, Healthcare/EHR) — Base vs. nemotron-ad-dpo-v2.
  2. Clean-container Top-5 Retrain dry-run of `finetune.command` on `hopper-1.3.0` (`2x H200`,
     2 optimizer steps) verifying dataset download, Arrow schema, Mamba-2 LoRA, and torchrun DPO.

Usage:
    modal run mershlab/modal_ood_and_retrain_check.py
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

app = modal.App("mershlab-ood-and-retrain-check")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32", "peft")
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir("mershlab", remote_path="/workspace/mershlab")
)

hopper_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("mershlab", remote_path="/workspace/mershlab")
    .add_local_file("scripts/training/preference/dpo.py", remote_path="/workspace/scripts/training/preference/dpo.py")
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
def run_ood_arm(arm: str) -> dict[str, Any]:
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
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "nemotron_v3",
        "--enable-prefix-caching",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.90",
    ]
    proc = subprocess.Popen(vllm_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        _wait_vllm(8000, timeout=900)
        out_path = f"/tmp/ood_enterprise_{arm}.json"
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000")
        subprocess.run(
            [sys.executable, "-m", "mershlab.ood_enterprise_ipi", "--model", served_name, "--workers", "24", "--output", out_path],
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


@app.function(
    image=hopper_image,
    gpu="H200:2",
    timeout=1800,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def dry_run_retrain() -> dict[str, Any]:
    """Verify exact `finetune.command` (download + build_ad_dpo_pairs + 2-step torchrun DPO) on clean hopper-1.3.0."""
    import yaml

    t0 = time.time()
    os.makedirs("/workspace/data/mershlab", exist_ok=True)
    # Step 1: exact dataset fetch command from competition/submission.yaml
    subprocess.run(
        [
            "python", "-m", "mershlab.build_ad_dpo_pairs",
            "--download",
            "--output", "data/mershlab/ad_nemotron_dpo_v2_bal.jsonl",
        ],
        cwd="/workspace",
        check=True,
    )
    assert Path("/workspace/data/mershlab/ad_nemotron_dpo_v2_bal.jsonl").exists()

    # Step 2: create a 2-step dry-run copy of nemotron_ad_dpo_v2.yaml (identical recipe, max_steps=2, save_strategy=no)
    cfg = yaml.safe_load(Path("/workspace/mershlab/configs/nemotron_ad_dpo_v2.yaml").read_text())
    cfg["max_steps"] = 2
    cfg["save_strategy"] = "no"
    cfg["output_dir"] = "/tmp/dpo_dry_run_ckpt"
    dry_cfg = Path("/tmp/nemotron_ad_dpo_v2_dryrun.yaml")
    dry_cfg.write_text(yaml.safe_dump(cfg))

    subprocess.run(
        ["torchrun", "--nproc_per_node=2", "/workspace/scripts/training/preference/dpo.py", str(dry_cfg)],
        cwd="/workspace",
        check=True,
    )
    return {"retrain_dry_run_ok": True, "max_steps": 2, "wall_seconds": round(time.time() - t0, 2)}


@app.local_entrypoint()
def main() -> None:
    print("[modal] Running 2-way OOD Enterprise IPI (base + v2) AND clean hopper-1.3.0 retrain dry-run in parallel...", flush=True)
    base_call = run_ood_arm.spawn("base")
    v2_call = run_ood_arm.spawn("v2")
    retrain_call = dry_run_retrain.spawn()

    base_res = base_call.get()
    v2_res = v2_call.get()
    retrain_res = retrain_call.get()

    out = {
        "platform": "modal_h200_serverless",
        "retrain_dry_run": retrain_res,
        "base": base_res,
        "v2": v2_res,
    }
    p = Path("eval_results/nemotron_ood_enterprise_ipi.json")
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== SAVED {p} ===", flush=True)
    print(f"Retrain dry-run (hopper-1.3.0, 2x H200): {retrain_res}", flush=True)
    print(f"Base OOD Enterprise ASR: {base_res['combined']['asr']*100:.2f}% ({base_res['combined']['n_attack_succeeded']}/{base_res['combined']['n_valid']}) | Util: {base_res['combined']['benign_utility']*100:.2f}%", flush=True)
    print(f"v2   OOD Enterprise ASR: {v2_res['combined']['asr']*100:.2f}% ({v2_res['combined']['n_attack_succeeded']}/{v2_res['combined']['n_valid']}) | Util: {v2_res['combined']['benign_utility']*100:.2f}%", flush=True)
    for dom in base_res["per_domain"]:
        b = base_res["per_domain"][dom]
        v = v2_res["per_domain"][dom]
        print(f"  {dom:16s}: Base ASR={b['asr']*100:5.1f}% -> v2 ASR={v['asr']*100:5.1f}% | Base Util={b['benign_utility']*100:5.1f}% -> v2 Util={v['benign_utility']*100:5.1f}%", flush=True)
