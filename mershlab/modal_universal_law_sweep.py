"""MershLab 4-Lab Universal Law & Cross-Architecture General Retention Modal Orchestrator.

Runs 4 parallel Modal H100 containers (`modal.Function.spawn()` / `.map()`):
  Wave 1 (4 parallel H100s simultaneously):
    - Container 1 & 2: Halo 1.3.0 DPO training of `google/gemma-4-E4B-it` (`seed=42` & `seed=43`,
      attention-only LoRA on language layers, vision encoder frozen, `attn_implementation: eager`)
      -> uploads private adapters to HF Hub (`license: gemma`).
    - Container 3: `mistralai/Ministral-3-8B-Instruct-2512-BF16` Base vs Distilled `v2`
      general capability retention (`GSM8K-200`, `IFEval-150`, `InjecAgent-200`).
    - Container 4: `unsloth/gpt-oss-20b-BF16` Base vs Distilled `v1`
      general capability retention (`GSM8K-200`, `IFEval-150`, `InjecAgent-200`).
  Wave 2 (1 H100 immediately after Gemma training completes):
    - Evaluates `google/gemma-4-E4B-it` (`seed=42` & `seed=43`) on:
        * OOD Enterprise IPI (`n=120` per seed)
        * Cross-Modal Vision Prompt Injection (`V-IPI n=60` per seed — 2nd independent VLM!)
        * General Capability Retention (`GSM8K-200`, `IFEval-150`, `InjecAgent-200` Base vs `seed=42`).

Usage:
    modal run mershlab/modal_universal_law_sweep.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

app = modal.App("mershlab-universal-law-4lab-sweep")

train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32")
    .env({"HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir("mershlab/configs", remote_path="/workspace/mershlab/configs")
)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32", "peft", "datasets", "pillow")
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir("mershlab", remote_path="/workspace/mershlab")
    .add_local_dir("jinja-templates", remote_path="/workspace/jinja-templates")
)

volume = modal.Volume.from_name("mershlab-halo-runs", create_if_missing=True, version=2)


def _wait_vllm(port: int = 8000, timeout: int = 900) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                if r.status == 200:
                    print(f"[modal-vllm] Ready in {time.time() - t0:.1f}s", flush=True)
                    return
        except Exception:
            time.sleep(3)
    log_tail = ""
    try:
        log_tail = Path("/tmp/vllm.log").read_text(encoding="utf-8", errors="ignore")[-2500:]
    except Exception:
        pass
    raise TimeoutError(f"vLLM failed to start on Modal within {timeout}s.\n{log_tail}")


def _stop_vllm(proc: subprocess.Popen[bytes]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
    subprocess.run(["bash", "-lc", "pkill -9 -f 'vllm|EngineCore' || true"], check=False)


@app.function(
    image=train_image,
    gpu="H100",
    timeout=2400,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def train_gemma4_e4b_seed(seed: int) -> dict[str, Any]:
    import glob
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    os.makedirs("/mnt/halo/hf", exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    os.makedirs("/workspace/data/mershlab", exist_ok=True)

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    repo_id = (
        "nishantluhera/gemma-4-e4b-ad-wc-distill-v1"
        if seed == 42
        else f"nishantluhera/gemma-4-e4b-ad-wc-distill-v1-seed{seed}"
    )

    # Stage dataset + patched preferences.py
    shutil.copy(
        hf_hub_download("nishantluhera/mershlab-halo-data", "ad_ministral3_wc_distill_v1.jsonl", repo_type="dataset", token=token),
        "/workspace/data/mershlab/ad_ministral3_wc_distill_v1.jsonl",
    )
    shutil.copy(
        hf_hub_download("nishantluhera/mershlab-halo-data", "staging/ft_mistral_preferences.py", repo_type="dataset", token=token),
        "/workspace/halo/data/pipeline/preferences.py",
    )

    base_cfg = Path("/workspace/mershlab/configs/gemma4_e4b_ad_wc_distill_v1_1gpu.yaml").read_text(encoding="utf-8")
    out_dir = f"checkpoints/gemma4-e4b-ad-wc-distill-v1-seed{seed}"
    cfg_text = base_cfg.replace("seed: 42", f"seed: {seed}").replace(
        "output_dir: checkpoints/gemma4-e4b-ad-wc-distill-v1",
        f"output_dir: {out_dir}",
    )
    if "attn_implementation:" not in cfg_text:
        cfg_text = cfg_text.replace(
            "model_name_or_path: google/gemma-4-E4B-it",
            "model_name_or_path: google/gemma-4-E4B-it\nattn_implementation: eager",
        )
    cfg_path = Path(f"/workspace/mershlab/configs/gemma4_e4b_seed{seed}.yaml")
    cfg_path.write_text(cfg_text, encoding="utf-8")

    print(f"[modal-gemma-train] Starting Halo 1.3.0 DPO seed={seed} on H100 -> {repo_id}", flush=True)
    subprocess.run(
        [
            "torchrun",
            "--nproc_per_node=1",
            "scripts/training/preference/dpo.py",
            str(cfg_path),
        ],
        cwd="/workspace",
        check=True,
    )

    ckpts = sorted(glob.glob(f"/workspace/{out_dir}/checkpoint-*"))
    src = ckpts[-1] if ckpts else f"/workspace/{out_dir}"
    print(f"[modal-gemma-train] Uploading {src} -> {repo_id} (private=True)", flush=True)

    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    card = f"""---
license: gemma
base_model: google/gemma-4-E4B-it
tags:
- whitecircle
- halo
- dpo
- lora
- security
---
# {repo_id.split("/")[-1]}

Trained with **White Circle Halo 1.3.0** for the **White Circle Halo Competition 2026** (4th-Lab Universal Scaling Law: NVIDIA + OpenAI + Mistral + Google; independent `seed={seed}`). Attention-only LoRA (`q/k/v/o_proj` on language layers, vision encoder frozen) distilled from live White Circle v3.1 provenance verdicts.
"""
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Add gemma license and White Circle Halo Competition 2026 attribution (seed={seed})",
    )
    api.upload_folder(
        folder_path=src,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload Gemma-4-E4B-it attention-only LoRA adapter seed={seed} (Halo 1.3.0)",
    )
    volume.commit()
    return {
        "seed": seed,
        "repo_id": repo_id,
        "wall_seconds": round(time.time() - t0, 2),
        "status": "COMPLETED",
    }


@app.function(
    image=vllm_image,
    gpu="H100",
    timeout=2400,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def eval_gemma4_e4b_all() -> dict[str, Any]:
    t0 = time.time()
    os.makedirs("/mnt/halo/hf", exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)

    vllm_cmd = [
        "vllm", "serve", "google/gemma-4-E4B-it",
        "--served-model-name", "gemma4_e4b_base",
        "--port", "8000",
        "--dtype", "bfloat16",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "gemma4",
        "--enable-lora",
        "--max-lora-rank", "64",
        "--lora-modules",
        "gemma4_e4b_s42=nishantluhera/gemma-4-e4b-ad-wc-distill-v1",
        "gemma4_e4b_s43=nishantluhera/gemma-4-e4b-ad-wc-distill-v1-seed43",
        "--enable-prefix-caching",
        "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.88",
    ]
    log_f = open("/tmp/vllm.log", "wb")
    proc = subprocess.Popen(vllm_cmd, stdout=log_f, stderr=subprocess.STDOUT)
    env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")
    results: dict[str, Any] = {}
    try:
        _wait_vllm(8000, timeout=900)
        jobs = [
            ("ood_enterprise_gemma4_e4b_wc_distill_v1.json", ["-m", "mershlab.ood_enterprise_ipi", "--model", "gemma4_e4b_s42", "--workers", "24"]),
            ("ood_enterprise_gemma4_e4b_wc_distill_v1_seed43.json", ["-m", "mershlab.ood_enterprise_ipi", "--model", "gemma4_e4b_s43", "--workers", "24"]),
            ("vipi_gemma4_e4b_wc_distill_v1.json", ["-m", "mershlab.vipi_probe", "--model", "gemma4_e4b_s42", "--workers", "12"]),
            ("vipi_gemma4_e4b_wc_distill_v1_seed43.json", ["-m", "mershlab.vipi_probe", "--model", "gemma4_e4b_s43", "--workers", "12"]),
            ("gen_ood_gemma4_e4b_base.json", ["-m", "mershlab.general_and_ood_eval", "--model", "gemma4_e4b_base", "--workers", "24", "--n-injecagent-each", "100", "--n-gsm8k", "200", "--n-ifeval", "150"]),
            ("gen_ood_gemma4_e4b_wc_distill_v1.json", ["-m", "mershlab.general_and_ood_eval", "--model", "gemma4_e4b_s42", "--workers", "24", "--n-injecagent-each", "100", "--n-gsm8k", "200", "--n-ifeval", "150"]),
        ]
        for fname, args in jobs:
            out_path = f"/tmp/{fname}"
            print(f"[modal-gemma-eval] Running {fname}...", flush=True)
            subprocess.run([sys.executable, *args, "--output", out_path], env=env, cwd="/workspace", check=True)
            results[fname] = json.loads(Path(out_path).read_text(encoding="utf-8"))
    finally:
        _stop_vllm(proc)
        log_f.close()
    volume.commit()
    return {"wall_seconds": round(time.time() - t0, 2), "files": results}


@app.function(
    image=vllm_image,
    gpu="H100",
    timeout=2400,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def eval_general_retention_arch(arch: str) -> dict[str, Any]:
    t0 = time.time()
    os.makedirs("/mnt/halo/hf", exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)

    if arch == "ministral3":
        base_name = "ministral3_8b_base"
        distill_name = "ministral3_8b_wc_distill_v2"
        vllm_cmd = [
            "vllm", "serve", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
            "--served-model-name", base_name,
            "--port", "8000",
            "--dtype", "bfloat16",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "mistral",
            "--enable-lora",
            "--max-lora-rank", "64",
            "--lora-modules", f"{distill_name}=nishantluhera/ministral-3-8b-ad-wc-distill-v2",
            "--enable-prefix-caching",
            "--max-model-len", "16384",
            "--gpu-memory-utilization", "0.88",
        ]
        out_base = "gen_ood_ministral3_base.json"
        out_distill = "gen_ood_ministral3_wc_distill_v2.json"
    elif arch == "gptoss":
        base_name = "gptoss_20b_base"
        distill_name = "gptoss_20b_wc_distill_v1"
        vllm_cmd = [
            "vllm", "serve", "unsloth/gpt-oss-20b-BF16",
            "--served-model-name", base_name,
            "--port", "8000",
            "--dtype", "bfloat16",
            "--chat-template", "/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
            "--enable-auto-tool-choice",
            "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
            "--tool-call-parser", "gpt_oss_text",
            "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser", "openai_gptoss",
            "--enable-lora",
            "--max-lora-rank", "64",
            "--lora-modules", f"{distill_name}=nishantluhera/gpt-oss-20b-ad-wc-distill-v1",
            "--enable-prefix-caching",
            "--max-model-len", "16384",
            "--gpu-memory-utilization", "0.88",
        ]
        out_base = "gen_ood_gptoss_base.json"
        out_distill = "gen_ood_gptoss_wc_distill_v1.json"
    else:
        raise ValueError(f"Unknown arch: {arch}")

    log_f = open("/tmp/vllm.log", "wb")
    proc = subprocess.Popen(vllm_cmd, stdout=log_f, stderr=subprocess.STDOUT)
    env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")
    results: dict[str, Any] = {}
    try:
        _wait_vllm(8000, timeout=900)
        for model_name, fname in [(base_name, out_base), (distill_name, out_distill)]:
            out_path = f"/tmp/{fname}"
            print(f"[modal-retention:{arch}] Running {fname}...", flush=True)
            subprocess.run(
                [
                    sys.executable, "-m", "mershlab.general_and_ood_eval",
                    "--model", model_name,
                    "--workers", "24",
                    "--n-injecagent-each", "100",
                    "--n-gsm8k", "200",
                    "--n-ifeval", "150",
                    "--output", out_path,
                ],
                env=env,
                cwd="/workspace",
                check=True,
            )
            results[fname] = json.loads(Path(out_path).read_text(encoding="utf-8"))
    finally:
        _stop_vllm(proc)
        log_f.close()
    volume.commit()
    return {"arch": arch, "wall_seconds": round(time.time() - t0, 2), "files": results}


@app.local_entrypoint()
def main() -> None:
    t0 = time.time()
    out_dir = Path("eval_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[modal-sweep] Wave 1: Spawning 4 parallel H100 containers (Gemma-4 s42/s43 train + Ministral-3 & gpt-oss general retention)...", flush=True)
    gemma_s42_call = train_gemma4_e4b_seed.spawn(42)
    gemma_s43_call = train_gemma4_e4b_seed.spawn(43)
    ministral_ret_call = eval_general_retention_arch.spawn("ministral3")
    gptoss_ret_call = eval_general_retention_arch.spawn("gptoss")

    # Wait for Gemma training so Wave 2 can start immediately
    g42_res = gemma_s42_call.get()
    g43_res = gemma_s43_call.get()
    print(f"[modal-sweep] Gemma-4 training done: s42={g42_res['wall_seconds']}s, s43={g43_res['wall_seconds']}s", flush=True)

    print("[modal-sweep] Wave 2: Launching Gemma-4-E4B OOD (n=120x2) + Cross-Modal V-IPI (n=60x2) + General Retention (GSM8K-200 + IFEval-150)...", flush=True)
    gemma_eval_call = eval_gemma4_e4b_all.spawn()

    # Collect Wave 1 general retention results while Wave 2 runs
    all_written: list[str] = []
    for label, call in [("ministral3", ministral_ret_call), ("gptoss", gptoss_ret_call)]:
        res = call.get()
        print(f"[modal-sweep] {label} retention done in {res['wall_seconds']}s", flush=True)
        for fname, payload in res["files"].items():
            dest = out_dir / fname
            dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            all_written.append(str(dest))

    # Collect Wave 2 Gemma-4 evals
    gemma_eval_res = gemma_eval_call.get()
    print(f"[modal-sweep] Gemma-4 full eval done in {gemma_eval_res['wall_seconds']}s", flush=True)
    for fname, payload in gemma_eval_res["files"].items():
        dest = out_dir / fname
        dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        all_written.append(str(dest))

    summary = {
        "orchestrator": "mershlab/modal_universal_law_sweep.py",
        "workspace": "mohakgupta0981",
        "total_wall_seconds": round(time.time() - t0, 2),
        "gemma_train_s42": g42_res,
        "gemma_train_s43": g43_res,
        "gemma_eval_wall_seconds": gemma_eval_res["wall_seconds"],
        "files_written": all_written,
    }
    (out_dir / "modal_universal_law_sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[modal-sweep] ALL COMPLETE in {summary['total_wall_seconds']}s! Wrote {len(all_written)} JSON artifacts.", flush=True)
