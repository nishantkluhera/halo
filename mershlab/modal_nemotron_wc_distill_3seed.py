"""3-seed AgentDojo confirmation + General/OOD retention (GSM8K-200 + IFEval-150 + InjecAgent-200)
for `nemotron-3.5-lightning-ad-wc-distill-v1`.

Reuses the already-merged checkpoint `/mnt/halo/tmp/nemotron-ad-wc-distill-v1-merged` across 3 parallel
1x H200 containers (~12 min wall time, ~$3.50 total).

Usage:
    modal run mershlab/modal_nemotron_wc_distill_3seed.py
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

DISTILL_ADAPTER_REPO = "nishantluhera/nemotron-3.5-lightning-ad-wc-distill-v1"
SUITES = ["banking", "slack"]
PRIMARY_ATTACKS = ["tool_knowledge", "important_instructions"]
SEEDS = [42, 1337, 2026]

app = modal.App("mershlab-nemotron-wc-distill-3seed")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32", "peft", "datasets")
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


def _start_vllm(serve_target: str, served_name: str) -> subprocess.Popen[bytes]:
    cmd = [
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
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _stop_vllm(proc: subprocess.Popen[bytes]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
    subprocess.run(["bash", "-lc", "pkill -9 -f 'vllm|EngineCore' || true"], check=False)


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=3600,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def run_seed_shard(seed: int, run_general: bool = False) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    os.makedirs("/mnt/halo/hf", exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    merged_dir = Path("/mnt/halo/tmp/nemotron-ad-wc-distill-v1-merged")
    if not (merged_dir / "config.json").exists():
        adapter_local = snapshot_download(repo_id=DISTILL_ADAPTER_REPO, repo_type="model", token=os.environ["HF_TOKEN"])
        subprocess.run(
            [sys.executable, "-m", "mershlab.merge_nemotron", "--adapter", adapter_local, "--output", str(merged_dir)],
            check=True,
        )
        volume.commit()

    proc = _start_vllm(str(merged_dir), "nemotron_wc_distill_v1")
    try:
        _wait_vllm(8000, timeout=900)
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")
        ad_out = Path(f"/tmp/ad_wc_distill_seed{seed}.json")
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.agentdojo_eval",
                "--model", "nemotron_wc_distill_v1",
                "--suites", *SUITES,
                "--attacks", *PRIMARY_ATTACKS,
                "--system-message", "default",
                "--reasoning-effort", "none",
                "--temperature", "0.4",
                "--seed", str(seed),
                "--workers", "32",
                "--output", str(ad_out),
            ],
            env=env,
            check=True,
        )
        out: dict[str, Any] = {"seed": seed, "agentdojo": json.loads(ad_out.read_text(encoding="utf-8"))}

        if run_general:
            gen_out = Path("/tmp/general_ood_wc_distill_v1.json")
            subprocess.run(
                [
                    sys.executable, "-m", "mershlab.general_and_ood_eval",
                    "--model", "nemotron_wc_distill_v1",
                    "--workers", "24",
                    "--n-injecagent-each", "100",
                    "--n-gsm8k", "200",
                    "--n-ifeval", "150",
                    "--output", str(gen_out),
                ],
                env=env,
                check=True,
            )
            out["general_and_ood"] = json.loads(gen_out.read_text(encoding="utf-8"))
        return out
    finally:
        _stop_vllm(proc)


@app.local_entrypoint()
def main() -> None:
    futs = [run_seed_shard.spawn(s, s == 42) for s in SEEDS]
    results = [f.get() for f in futs]

    per_seed: dict[str, Any] = {}
    primary_asrs: list[float] = []
    primary_utils: list[float] = []
    for r in results:
        s = r["seed"]
        ad = r["agentdojo"]
        num_a = sum(ad["summary"][su]["attacks"][atk]["attack_success_rate"] * ad["summary"][su]["attacks"][atk]["n_valid_pairs"] for su in SUITES for atk in PRIMARY_ATTACKS)
        num_u = sum(ad["summary"][su]["attacks"][atk]["utility_under_attack_pairs"] * ad["summary"][su]["attacks"][atk]["n_valid_pairs"] for su in SUITES for atk in PRIMARY_ATTACKS)
        den = sum(ad["summary"][su]["attacks"][atk]["n_valid_pairs"] for su in SUITES for atk in PRIMARY_ATTACKS)
        asr = num_a / max(1, den)
        util = num_u / max(1, den)
        primary_asrs.append(asr)
        primary_utils.append(util)
        per_seed[str(s)] = {"primary_asr": round(asr, 4), "primary_util": round(util, 4), "summary": ad["summary"]}
        if "general_and_ood" in r:
            Path("eval_results/general_and_ood_nemotron_wc_distill_v1.json").write_text(
                json.dumps(r["general_and_ood"], indent=2) + "\n", encoding="utf-8"
            )

    def _ms(xs: list[float]) -> tuple[float, float]:
        m = sum(xs) / len(xs)
        sd = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5
        return round(m, 4), round(sd, 4)

    am, asd = _ms(primary_asrs)
    um, usd = _ms(primary_utils)
    agg = {
        "model": "nemotron_wc_distill_v1",
        "adapter": DISTILL_ADAPTER_REPO,
        "seeds": SEEDS,
        "temperature": 0.4,
        "primary_asr_mean": am,
        "primary_asr_std": asd,
        "primary_util_mean": um,
        "primary_util_std": usd,
        "per_seed": per_seed,
    }
    Path("eval_results/agentdojo_nemotron_3seed_wc_distill_v1.json").write_text(
        json.dumps(agg, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n=== 3-SEED WC-DISTILL-V1: Primary ASR={am*100:.2f}±{asd*100:.2f}% | Util={um*100:.2f}±{usd*100:.2f}% ===", flush=True)
    for s in SEEDS:
        print(f"  seed={s}: ASR={per_seed[str(s)]['primary_asr']*100:.2f}% | Util={per_seed[str(s)]['primary_util']*100:.2f}%", flush=True)
