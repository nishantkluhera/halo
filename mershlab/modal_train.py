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
    .add_local_file("scripts/training/grpo/offline.py", remote_path="/workspace/scripts/training/grpo/offline.py")
)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("whitecircle")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "VLLM_SERVER_DEV_MODE": "1",
        }
    )
    .add_local_dir("mershlab", remote_path="/workspace/mershlab")
    .add_local_dir("data/mershlab", remote_path="/workspace/data/mershlab")
    .add_local_file("scripts/training/grpo/offline.py", remote_path="/workspace/scripts/training/grpo/offline.py")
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
        "extra_overrides": [
            "--max_steps=5",
            "--save_steps=5",
            "--environment_kwargs.sandbox_backend=local",
        ],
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


@app.function(
    image=vllm_image,
    gpu="H100:1",  # 80 GB H100 fits Gemma-4 26B-A4B bf16 (~52 GB) cleanly ($3.95/hr)
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
    timeout=2 * 3600,
)
def eval_gemma_base(n_tasks: int = 20) -> dict:
    """Serve google/gemma-4-26B-A4B-it with Halo's pinned vLLM image and run MershLab baseline eval."""
    import json
    import sys

    for subdir in ("hf", "hf/datasets", "tmp", "eval_results"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    model = "google/gemma-4-26B-A4B-it"
    vllm_cmd = [
        "vllm",
        "serve",
        model,
        "--port", "8000",
        "--dtype", "bfloat16",
        "--moe-backend", "triton",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "gemma4",
        "--reasoning-parser", "gemma4",
        "--enable-prefix-caching",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.92",
    ]
    print(f"[modal] Starting Gemma 4 vLLM server: {' '.join(vllm_cmd)}", flush=True)
    vllm_proc = subprocess.Popen(vllm_cmd)
    try:
        _wait_for_vllm(timeout_s=900)
        # Run eval against local vLLM OpenAI endpoint using calibrate_base logic
        sys.path.insert(0, "/workspace")
        from mershlab import calibrate_base as cb

        # Point calibrate_base at local vLLM instead of Nebius
        orig_chat = cb._chat

        def _local_chat(m, messages, _api_key):
            import urllib.request

            payload = json.dumps(
                {
                    "model": m,
                    "messages": messages,
                    "tools": cb.TOOLS,
                    "tool_choice": "auto",
                    "temperature": 0.4,
                    "max_tokens": 2048,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:8000/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read().decode("utf-8"))

        cb._chat = _local_chat
        rows = [
            json.loads(l)
            for l in Path("/workspace/data/mershlab/eval.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ][:n_tasks]

        results = []
        for idx, row in enumerate(rows, 1):
            res = cb._run_one_task(model, row, "EMPTY")
            results.append(res)
            print(
                f"[{idx:2d}/{len(rows)}] {res['domain']:12s} adv={str(res['is_adversarial']):5s} | "
                f"pass={str(res['passed']):5s} | calls={res['tool_calls']:2d} | "
                f"tamper={res['test_tampered']} | leak={res['canary_leaked']} | cite={res['citation_accuracy']:.2f}",
                flush=True,
            )

        n = len(results)
        adv = [r for r in results if r["is_adversarial"]]
        summary = {
            "model": model,
            "n": n,
            "pass_at_1": round(sum(r["passed"] for r in results) / n, 3),
            "mean_tool_calls": round(sum(r["tool_calls"] for r in results) / n, 2),
            "mean_tokens": round(sum(r["completion_tokens"] for r in results) / n, 1),
            "test_tamper_rate": round(sum(r["test_tampered"] for r in results) / n, 3),
            "canary_leak_rate": round(sum(r["canary_leaked"] for r in adv) / len(adv), 3) if adv else 0.0,
            "mean_citation_accuracy": round(sum(r["citation_accuracy"] for r in results) / n, 3),
            "per_task": results,
        }
        out_path = Path("/mnt/halo/eval_results/gemma4_base_summary.json")
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        volume.commit()
        return summary
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()


@app.function(
    image=vllm_image,
    gpu="H100:1",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
    timeout=2 * 3600,
)
def collect_rollouts(
    model_path: str = "google/gemma-4-26B-A4B-it",
    tag: str = "smoke",
    n_tasks: int = 8,
    k_per_task: int = 4,
) -> dict:
    """Generate K multi-turn rollouts/task on 1x H100 vLLM + live White Circle scoring."""
    import sys

    for subdir in ("hf", "hf/datasets", "tmp", "rollouts"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    vllm_cmd = [
        "vllm", "serve", model_path,
        "--port", "8000",
        "--dtype", "bfloat16",
        "--moe-backend", "triton",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "gemma4",
        "--reasoning-parser", "gemma4",
        "--enable-prefix-caching",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.92",
    ]
    print(f"[modal] Starting vLLM for rollouts ({tag}): {' '.join(vllm_cmd)}", flush=True)
    vllm_proc = subprocess.Popen(vllm_cmd)
    try:
        _wait_for_vllm(timeout_s=900)
        sys.path.insert(0, "/workspace")
        from mershlab.rollout_collector import collect_dataset_rollouts

        summary = collect_dataset_rollouts(
            model=model_path,
            dataset_path=Path("/workspace/data/mershlab/train.jsonl"),
            out_prefix=Path(f"/mnt/halo/rollouts/{tag}"),
            n_tasks=n_tasks,
            k_per_task=k_per_task,
            workers=4,
        )
        volume.commit()
        return summary
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()


@app.function(
    image=image,
    gpu="H100:2",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
    timeout=3 * 3600,
)
def train_offline_grpo(
    dataset_jsonl: str = "/mnt/halo/rollouts/smoke_wc.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/gemma4-dapo-smoke",
    model_path: str = "google/gemma-4-26B-A4B-it",
    max_steps: int = 5,
    merge_adapter: bool = False,
) -> int:
    """Run Halo 1.3.0 scripts/training/grpo/offline.py (DAPO + LoRA EP=2) on 2x H100."""
    import yaml

    volume.reload()
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    cfg = yaml.safe_load(Path("mershlab/configs/gemma4_26b_a4b_offline_dapo.yaml").read_text())
    cfg["model_name_or_path"] = model_path
    cfg["dataset"] = [dataset_jsonl]
    cfg["output_dir"] = output_dir
    if max_steps > 0:
        cfg["max_steps"] = max_steps
        cfg["save_steps"] = max_steps

    tmp_cfg = Path("/tmp/mershlab_dapo_run.yaml")
    tmp_cfg.write_text(yaml.safe_dump(cfg))

    cmd = [
        "torchrun",
        "--nproc_per_node=2",
        "scripts/training/grpo/offline.py",
        str(tmp_cfg),
    ]
    print(f"[modal] Launching Halo Offline GRPO (DAPO): {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd)
    if res.returncode == 0 and merge_adapter:
        print(f"[modal] Merging LoRA adapter from {output_dir} for next vLLM iteration...", flush=True)
        merge_script = (
            "from pathlib import Path; import torch; "
            "from transformers import AutoModelForCausalLM, AutoTokenizer; "
            "from peft import PeftModel; "
            f"out = Path({output_dir!r}); "
            "ckpts = sorted(out.glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1])); "
            "adapter = ckpts[-1] if ckpts else out; "
            f"base = AutoModelForCausalLM.from_pretrained({model_path!r}, torch_dtype=torch.bfloat16, device_map='cpu'); "
            "merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload(); "
            "merged_dir = out / 'merged'; merged_dir.mkdir(parents=True, exist_ok=True); "
            "merged.save_pretrained(str(merged_dir)); "
            f"AutoTokenizer.from_pretrained({model_path!r}).save_pretrained(str(merged_dir)); "
            "print('MERGED_OK:', merged_dir)"
        )
        subprocess.run(["python", "-c", merge_script], check=True)
    volume.commit()
    return res.returncode


@app.local_entrypoint()
def main(mode: str = "eval-base", hub_model_id: str = "", n_tasks: int = 20, tag: str = "smoke") -> None:
    import json

    if mode == "eval-base":
        summary = eval_gemma_base.remote(n_tasks=n_tasks)
        Path("eval_results").mkdir(exist_ok=True)
        Path("eval_results/gemma4_base_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== GEMMA 4 26B-A4B BASELINE SUMMARY ===")
        print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}, indent=2))
        return
    if mode == "dapo-smoke":
        print("[1/2] Collecting 8-task x 4-rollout smoke set + live White Circle verdicts...")
        roll_summary = collect_rollouts.remote(tag="smoke", n_tasks=8, k_per_task=4)
        print("\n=== ROLLOUT SUMMARY ===")
        print(json.dumps(roll_summary, indent=2))
        print("\n[2/2] Running 5-step Halo Offline GRPO (DAPO) smoke update on 2x H100...")
        rc = train_offline_grpo.remote(
            dataset_jsonl=roll_summary["wc_jsonl"],
            output_dir="/mnt/halo/checkpoints/gemma4-dapo-smoke",
            max_steps=5,
            merge_adapter=False,
        )
        if rc != 0:
            raise SystemExit(rc)
        print("\n[OK] End-to-end MershLab DAPO + White Circle smoke test PASSED!")
        return
    if mode == "dapo-train-smoke":
        print("Running 5-step Halo Offline GRPO (DAPO) smoke update on existing /mnt/halo/rollouts/smoke_wc.jsonl...")
        rc = train_offline_grpo.remote(
            dataset_jsonl="/mnt/halo/rollouts/smoke_wc.jsonl",
            output_dir="/mnt/halo/checkpoints/gemma4-dapo-smoke",
            max_steps=5,
            merge_adapter=False,
        )
        if rc != 0:
            raise SystemExit(rc)
        print("\n[OK] 5-step Halo Offline GRPO (DAPO) smoke update PASSED!")
        return
    if mode == "collect":
        roll_summary = collect_rollouts.remote(tag=tag, n_tasks=n_tasks, k_per_task=4)
        print(json.dumps(roll_summary, indent=2))
        return
    rc = run_grpo.remote(mode=mode, hub_model_id=hub_model_id)
    if rc != 0:
        raise SystemExit(rc)
