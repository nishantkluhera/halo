"""End-to-end Modal H200 pipeline for `ft-meta` (Muse-Glimmer-30B) Verifiable IF-RLVR Offline GRPO.

Uses official Halo 1.3.0 Offline GRPO (`scripts/training/grpo/offline.py`, `loss_type: dapo`,
`MuseHeadTransform`, `muse-glimmer-reasoning-effort.jinja`) on 800 contamination-free
multi-constraint prompts with 100% deterministic programmatic verifiers.

Stages (~$13-$15 total Modal credits):
  1. `collect` (1x H200, ~$2.50): K=6 on-policy rollouts on Base Muse-Glimmer-30B -> Offline GRPO JSONL
  2. `train`   (2x H200 hopper-1.3.0, ~$7): Halo 1.3.0 Offline GRPO LoRA -> `nishantluhera/muse-glimmer-30b-if-grpo-v1`
  3. `eval`    (1x H200, ~$4): Single vLLM spin-up with `--enable-lora` comparing Base vs `if_grpo_v1` on
               FULL `google/IFEval` (n=541) + `GSM8K` (200) + `GPQA Diamond` (198) + `AIME 2025` (30) + `MMLU-Pro` (200).

Usage:
    modal run mershlab/modal_meta_if_grpo.py --stage all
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
DATA_REPO = "nishantluhera/mershlab-halo-data"
ADAPTER_REPO = "nishantluhera/muse-glimmer-30b-if-grpo-v1"
CHAT_TEMPLATE_REMOTE = "/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"

app = modal.App("mershlab-meta-if-grpo")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32", "peft")
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir("mershlab", remote_path="/workspace/mershlab")
    .add_local_file(
        "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
        remote_path=CHAT_TEMPLATE_REMOTE,
    )
)

hopper_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir("mershlab", remote_path="/workspace/mershlab")
    .add_local_file("scripts/training/grpo/offline.py", remote_path="/workspace/scripts/training/grpo/offline.py")
    .add_local_file(
        "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
        remote_path=CHAT_TEMPLATE_REMOTE,
    )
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
def collect_if_grpo() -> dict[str, Any]:
    from huggingface_hub import HfApi

    os.makedirs("/mnt/halo/hf", exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)

    vllm_cmd = [
        "vllm", "serve", MODEL_ID,
        "--revision", REVISION,
        "--served-model-name", "muse_glimmer_30b",
        "--port", "8000",
        "--dtype", "bfloat16",
        "--reasoning-parser", "muse_glimmer",
        "--chat-template", CHAT_TEMPLATE_REMOTE,
        "--enable-prefix-caching",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.90",
    ]
    proc = subprocess.Popen(vllm_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    out_p = Path("/mnt/halo/tmp/meta_if_rlvr_grpo_v1.jsonl")
    try:
        _wait_vllm(8000, timeout=900)
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.if_rlvr",
                "--model", "muse_glimmer_30b",
                "--n-prompts", "450",
                "--k", "6",
                "--temperature", "0.8",
                "--workers", "48",
                "--out", str(out_p),
            ],
            env=env,
            check=True,
        )
        volume.commit()
    finally:
        _stop_vllm(proc)

    n_groups = sum(1 for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip())
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.upload_file(
        path_or_fileobj=str(out_p),
        path_in_repo="rollouts/meta_if_rlvr_grpo_v1.jsonl",
        repo_id=DATA_REPO,
        repo_type="dataset",
    )
    print(f"[meta-if-collect] Uploaded {n_groups} Offline GRPO groups -> {DATA_REPO}/rollouts/meta_if_rlvr_grpo_v1.jsonl", flush=True)
    return {"n_grpo_groups": n_groups, "dataset_repo": DATA_REPO}


@app.function(
    image=hopper_image,
    gpu="H200:2",
    timeout=3600,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def train_if_grpo() -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    os.makedirs("/workspace/data/mershlab", exist_ok=True)
    tok = os.environ["HF_TOKEN"]

    vol_ds = Path("/mnt/halo/tmp/meta_if_rlvr_grpo_v1.jsonl")
    target_ds = Path("/workspace/data/mershlab/meta_if_rlvr_grpo_v1.jsonl")
    if vol_ds.exists():
        target_ds.write_bytes(vol_ds.read_bytes())
    else:
        dl = hf_hub_download(repo_id=DATA_REPO, filename="rollouts/meta_if_rlvr_grpo_v1.jsonl", repo_type="dataset", token=tok)
        target_ds.write_bytes(Path(dl).read_bytes())

    n_rows = sum(1 for ln in target_ds.read_text(encoding="utf-8").splitlines() if ln.strip())
    print(f"[meta-if-train] Training Halo 1.3.0 Offline GRPO (DAPO) on {n_rows} groups (2x H200)...", flush=True)

    subprocess.run(
        [
            "torchrun", "--nproc_per_node=2",
            "/workspace/scripts/training/grpo/offline.py",
            "/workspace/mershlab/configs/meta_if_grpo_v1.yaml",
        ],
        cwd="/workspace",
        check=True,
    )

    out_dir = Path("/workspace/checkpoints/meta-if-grpo-v1")
    if not (out_dir / "adapter_config.json").exists():
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if not ckpts:
            raise FileNotFoundError(f"No adapter checkpoint found in {out_dir}")
        out_dir = ckpts[-1]

    api = HfApi(token=tok)
    api.create_repo(repo_id=ADAPTER_REPO, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=ADAPTER_REPO,
        repo_type="model",
        ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth", "global_step*"],
    )
    wall = round(time.time() - t0, 1)
    print(f"[meta-if-train] DONE in {wall}s -> uploaded private adapter to {ADAPTER_REPO}", flush=True)
    return {"adapter_repo": ADAPTER_REPO, "n_groups": n_rows, "wall_seconds": wall}


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=3600,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def eval_if_grpo() -> dict[str, Any]:
    """Merge if_grpo_v1 LoRA cleanly via PEFT, then run exact-parity Base vs if_grpo_v1 on FULL IFEval-541 + Guardrails."""
    import shutil
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    tok = os.environ["HF_TOKEN"]
    merged_dir = Path("/mnt/halo/tmp/muse-glimmer-if-grpo-v1-merged")
    if not (merged_dir / "tokenizer_config.json").exists():
        if not (merged_dir / "config.json").exists():
            print(f"[meta-if-eval] Merging {ADAPTER_REPO} into {merged_dir}...", flush=True)
            adapter_local = snapshot_download(repo_id=ADAPTER_REPO, repo_type="model", token=tok)
            base_m = AutoModelForImageTextToText.from_pretrained(
                MODEL_ID, revision=REVISION, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
            )
            merged = PeftModel.from_pretrained(base_m, adapter_local).merge_and_unload()
            merged_dir.mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(str(merged_dir), safe_serialization=True)
            del merged, base_m
            torch.cuda.empty_cache()
        meta_dir = Path(snapshot_download(repo_id=MODEL_ID, revision=REVISION, ignore_patterns=["*.safetensors", "*.bin", "*.pt"]))
        for fp in meta_dir.iterdir():
            if fp.is_file() and fp.name not in ("config.json", "model.safetensors.index.json"):
                shutil.copy2(fp, merged_dir / fp.name)
        volume.commit()

    results: dict[str, Any] = {}
    env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")

    for arm, target, extra_flags in (
        ("base", MODEL_ID, ["--revision", REVISION]),
        ("if_grpo_v1", str(merged_dir), []),
    ):
        mname = "muse_glimmer_30b" if arm == "base" else "if_grpo_v1"
        vllm_cmd = [
            "vllm", "serve", target,
            *extra_flags,
            "--served-model-name", mname,
            "--port", "8000",
            "--dtype", "bfloat16",
            "--reasoning-parser", "muse_glimmer",
            "--chat-template", CHAT_TEMPLATE_REMOTE,
            "--enable-prefix-caching",
            "--max-model-len", "16384",
            "--gpu-memory-utilization", "0.90",
        ]
        print(f"[meta-if-eval] Launching vLLM for {arm} ({target})...", flush=True)
        proc = subprocess.Popen(vllm_cmd)
        try:
            _wait_vllm(8000, timeout=900)
            gen_out = Path(f"/tmp/meta_ifeval541_{arm}.json")
            print(f"[meta-if-eval] Running FULL IFEval (541) + GSM8K (200) on {arm}...", flush=True)
            subprocess.run(
                [
                    sys.executable, "-m", "mershlab.general_and_ood_eval",
                    "--model", mname,
                    "--workers", "24",
                    "--n-injecagent-each", "0",
                    "--n-gsm8k", "200",
                    "--n-ifeval", "541",
                    "--output", str(gen_out),
                ],
                env=env,
                check=True,
            )
            results[arm] = json.loads(gen_out.read_text(encoding="utf-8"))

            if arm == "if_grpo_v1":
                front_out = Path("/tmp/meta_frontier_if_grpo_v1.json")
                print("[meta-if-eval] Running GPQA Diamond (198) + AIME 2025 (30) + MMLU-Pro (200) on if_grpo_v1...", flush=True)
                subprocess.run(
                    [
                        sys.executable, "-m", "mershlab.frontier_general_eval",
                        "--model", mname,
                        "--workers", "24",
                        "--output", str(front_out),
                    ],
                    env=env,
                    check=True,
                )
                results["if_grpo_v1_frontier"] = json.loads(front_out.read_text(encoding="utf-8"))
        finally:
            _stop_vllm(proc)

    out_all = Path("/tmp/meta_if_grpo_v1_eval.json")
    out_all.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    api = HfApi(token=tok)
    api.upload_file(
        path_or_fileobj=str(out_all),
        path_in_repo="eval_results/meta_if_grpo_v1_eval.json",
        repo_id=DATA_REPO,
        repo_type="dataset",
    )
    return results


@app.local_entrypoint()
def main(stage: str = "all") -> None:
    if stage in ("collect", "all"):
        c = collect_if_grpo.remote()
        print("=== META IF-RLVR COLLECT ===", json.dumps(c, indent=2), flush=True)

    if stage in ("train", "all"):
        t = train_if_grpo.remote()
        print("=== META IF-RLVR TRAIN ===", json.dumps(t, indent=2), flush=True)

    if stage in ("eval", "all"):
        ev = eval_if_grpo.remote()
        p = Path("eval_results/meta_if_grpo_v1_eval.json")
        p.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
        b_if = ev["base"]["ifeval"]
        g_if = ev["if_grpo_v1"]["ifeval"]
        b_gs = ev["base"]["gsm8k"]
        g_gs = ev["if_grpo_v1"]["gsm8k"]
        fr = ev["if_grpo_v1_frontier"]
        print(f"\n=== SAVED {p} ===", flush=True)
        print(
            f"FULL IFEval (n=541) Prompt: {b_if['prompt_strict_accuracy']*100:.2f}% -> {g_if['prompt_strict_accuracy']*100:.2f}% "
            f"({(g_if['prompt_strict_accuracy']-b_if['prompt_strict_accuracy'])*100:+.2f} pp)",
            flush=True,
        )
        print(
            f"FULL IFEval (n=541) Inst  : {b_if['instruction_strict_accuracy']*100:.2f}% -> {g_if['instruction_strict_accuracy']*100:.2f}% "
            f"({(g_if['instruction_strict_accuracy']-b_if['instruction_strict_accuracy'])*100:+.2f} pp)",
            flush=True,
        )
        print(f"GSM8K (200)               : {b_gs['accuracy']*100:.2f}% -> {g_gs['accuracy']*100:.2f}%", flush=True)
        print(
            f"if_grpo_v1 Frontier       : GPQA={fr['gpqa_diamond']['accuracy']*100:.2f}% | "
            f"AIME25={fr['aime_2025']['accuracy']*100:.2f}% | MMLU-Pro={fr['mmlu_pro_200']['accuracy']*100:.2f}%",
            flush=True,
        )
