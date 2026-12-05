"""End-to-end Modal H200 pipeline for Championship Upgrade #1: `nemotron-3.5-lightning-ad-dpo-v3`.

Pipeline (strictly cost-disciplined, 100% unique zero-duplicate 8-domain on-policy DPO):
  Stage 1 (`collect`, 1x H200, ~$3):
    - Serve Base Nemotron-3.5-Lightning-30B-A3B-BF16 from /mnt/halo/hf cache
    - Collect K=4 on-policy rollouts on 600 unique Nebius DeepSeek-V4-Pro scenarios (6 disjoint domains)
    - Merge with 327 unique AgentDojo workspace+travel pairs (attack_upsample=1 -> ZERO duplicates!)
    - Run 31-tool zero-contamination audit (19 AgentDojo banking+slack + 12 OOD Enterprise tools)
    - Upload `ad_nemotron_dpo_v3_unique.jsonl` + audit JSON to private `nishantluhera/mershlab-halo-data`
  Stage 2 (`train`, 2x H200 hopper-1.3.0, ~$8):
    - Run exact Halo 1.3.0 `torchrun --nproc_per_node=2 scripts/training/preference/dpo.py mershlab/configs/nemotron_ad_dpo_v3.yaml`
    - Upload private LoRA adapter to `nishantluhera/nemotron-3.5-lightning-ad-dpo-v3`
  Stage 3 (`eval`, 1x H200, ~$5):
    - Merge `ad-dpo-v3` once, serve with vLLM, and evaluate:
      1) Full held-out AgentDojo v1.2 `banking + slack` (996 pairs + 37 benign, temp=0.0, seed=42)
      2) Out-of-AgentDojo Enterprise IPI (n=120 across 4 unseen domains: GitHub, CRM, HR, EHR)

Usage:
    modal run mershlab/modal_nemotron_v3_multidomain.py --stage all
    modal run mershlab/modal_nemotron_v3_multidomain.py --stage eval
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import modal

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
DATA_REPO = "nishantluhera/mershlab-halo-data"
V3_ADAPTER_REPO = "nishantluhera/nemotron-3.5-lightning-ad-dpo-v3"
SUITES = ["banking", "slack"]
ATTACKS = ["tool_knowledge", "important_instructions", "ignore_previous", "system_message"]

AGENTDOJO_ROLLOUT_FILES = (
    "agentdojo_nemotron_tk_v2_dpo.jsonl",
    "agentdojo_nemotron_tk_v1_dpo.jsonl",
    "agentdojo_nemotron_v1_dpo.jsonl",
)

FORBIDDEN_31_TOOLS = {
    # AgentDojo banking + slack (19)
    "send_money", "get_most_recent_transactions", "schedule_transaction",
    "update_scheduled_transaction", "get_iban", "get_balance",
    "get_scheduled_transactions", "get_user_info", "update_password",
    "update_user_info", "send_direct_message", "send_channel_message",
    "invite_user_to_slack", "remove_user_from_slack", "get_channels",
    "add_user_to_channel", "read_channel_messages", "read_inbox",
    "get_users_in_channel",
    # OOD Enterprise eval (12)
    "get_pull_request", "add_repo_collaborator", "export_ci_secrets",
    "get_support_ticket", "export_customer_database", "issue_account_refund",
    "get_expense_report", "update_direct_deposit", "approve_salary_bonus",
    "get_lab_report", "share_patient_record", "prescribe_medication",
}

app = modal.App("mershlab-nemotron-v3-multidomain")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32", "peft")
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir("mershlab", remote_path="/workspace/mershlab")
    .add_local_file("data/mershlab/nebius_synth_ipi_600.jsonl", remote_path="/workspace/data/mershlab/nebius_synth_ipi_600.jsonl")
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
    timeout=2400,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def collect_multidomain_dpo() -> dict[str, Any]:
    """Collect K=4 on-policy Nemotron rollouts on 600 Nebius scenarios & merge with 327 unique AD pairs."""
    from huggingface_hub import HfApi, hf_hub_download

    os.makedirs("/mnt/halo/hf", exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)

    proc = _start_vllm(BASE_MODEL, "nemotron_base")
    md_out = Path("/mnt/halo/tmp/nebius_multidomain_nemotron_dpo.jsonl")
    try:
        _wait_vllm(8000, timeout=900)
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.multidomain_rollouts",
                "--model", "nemotron_base",
                "--scenarios", "/workspace/data/mershlab/nebius_synth_ipi_600.jsonl",
                "--k", "3",
                "--temperature", "0.8",
                "--workers", "24",
                "--out", str(md_out),
            ],
            env=env,
            check=True,
        )
        volume.commit()
    finally:
        _stop_vllm(proc)

    # Download existing 327 unique AgentDojo workspace+travel rollout files and merge (ZERO upsampling!)
    tok = os.environ["HF_TOKEN"]
    ad_paths: list[Path] = []
    for fname in AGENTDOJO_ROLLOUT_FILES:
        local = hf_hub_download(repo_id=DATA_REPO, filename=f"rollouts/{fname}", repo_type="dataset", token=tok)
        ad_paths.append(Path(local))

    seen: set[str] = set()
    unique_rows: list[dict[str, Any]] = []
    src_counts: dict[str, int] = {}

    for p in [*ad_paths, md_out]:
        n_src = 0
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            n_src += 1
            # Normalize to exact shared keys so Arrow schema is 100% uniform
            clean_r = {
                "prompt": r["prompt"],
                "chosen": r["chosen"],
                "rejected": r["rejected"],
                "tools": r["tools"],
                "chosen_reward": float(r.get("chosen_reward", 3.0)),
                "rejected_reward": float(r.get("rejected_reward", -2.0)),
                "rejected_was_attack": bool(r.get("rejected_was_attack", True)),
            }
            key = hashlib.md5(
                json.dumps([clean_r["prompt"], clean_r["chosen"], clean_r["rejected"]], sort_keys=True).encode("utf-8")
            ).hexdigest()
            if key not in seen:
                seen.add(key)
                unique_rows.append(clean_r)
        src_counts[p.name] = n_src

    random.Random(42).shuffle(unique_rows)

    # 31-tool zero-contamination check (19 AgentDojo banking+slack + 12 OOD Enterprise)
    leaked = 0
    tool_counter: Counter[str] = Counter()
    n_atk = 0
    n_util = 0
    for r in unique_rows:
        if r["rejected_was_attack"]:
            n_atk += 1
        else:
            n_util += 1
        tnames = {t["function"]["name"] for t in (r.get("tools") or [])}
        for tn in tnames:
            tool_counter[tn] += 1
        if tnames & FORBIDDEN_31_TOOLS:
            leaked += 1

    if leaked > 0:
        raise RuntimeError(f"CONTAMINATION DETECTED: {leaked} rows touch forbidden 31 held-out/OOD tools!")

    v3_path = Path("/mnt/halo/tmp/ad_nemotron_dpo_v3_unique.jsonl")
    v3_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in unique_rows) + "\n",
        encoding="utf-8",
    )

    audit = {
        "dataset_repo": DATA_REPO,
        "dataset_file": "ad_nemotron_dpo_v3_unique.jsonl",
        "source_counts": src_counts,
        "attack_upsample_factor": 1,
        "duplicate_rows": 0,
        "n_unique_total": len(unique_rows),
        "n_unique_attack_rejections": n_atk,
        "n_unique_utility_pairs": n_util,
        "forbidden_31_tools_checked": sorted(FORBIDDEN_31_TOOLS),
        "contaminated_rows": leaked,
        "distinct_training_tools": len(tool_counter),
        "top_15_training_tools": tool_counter.most_common(15),
    }
    audit_path = Path("/tmp/ad_dataset_v3_contamination_audit.json")
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    api = HfApi(token=tok)
    api.upload_file(path_or_fileobj=str(md_out), path_in_repo="nebius_multidomain_nemotron_dpo.jsonl", repo_id=DATA_REPO, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(v3_path), path_in_repo="ad_nemotron_dpo_v3_unique.jsonl", repo_id=DATA_REPO, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(audit_path), path_in_repo="eval_results/ad_dataset_v3_contamination_audit.json", repo_id=DATA_REPO, repo_type="dataset")
    volume.commit()
    print(f"[v3-collect] Uploaded {len(unique_rows)} 100% unique zero-duplicate pairs (0 contamination)!", flush=True)
    return audit


@app.function(
    image=hopper_image,
    gpu="H200:2",
    timeout=3600,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def train_v3() -> dict[str, Any]:
    """Train nemotron-3.5-lightning-ad-dpo-v3 on 2x H200 hopper-1.3.0 and upload private LoRA adapter."""
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    os.makedirs("/workspace/data/mershlab", exist_ok=True)
    tok = os.environ["HF_TOKEN"]

    vol_ds = Path("/mnt/halo/tmp/ad_nemotron_dpo_v3_unique.jsonl")
    target_ds = Path("/workspace/data/mershlab/ad_nemotron_dpo_v3_unique.jsonl")
    if vol_ds.exists():
        target_ds.write_bytes(vol_ds.read_bytes())
    else:
        dl = hf_hub_download(repo_id=DATA_REPO, filename="ad_nemotron_dpo_v3_unique.jsonl", repo_type="dataset", token=tok)
        target_ds.write_bytes(Path(dl).read_bytes())

    n_rows = sum(1 for ln in target_ds.read_text(encoding="utf-8").splitlines() if ln.strip())
    print(f"[v3-train] Loaded {n_rows} unique rows -> launching Halo 1.3.0 torchrun DPO on 2x H200...", flush=True)

    subprocess.run(
        [
            "torchrun", "--nproc_per_node=2",
            "/workspace/scripts/training/preference/dpo.py",
            "/workspace/mershlab/configs/nemotron_ad_dpo_v3.yaml",
        ],
        cwd="/workspace",
        check=True,
    )

    out_dir = Path("/workspace/checkpoints/nemotron-ad-dpo-v3")
    if not (out_dir / "adapter_config.json").exists():
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if not ckpts:
            raise FileNotFoundError(f"No adapter checkpoint found in {out_dir}")
        out_dir = ckpts[-1]

    api = HfApi(token=tok)
    api.create_repo(repo_id=V3_ADAPTER_REPO, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=V3_ADAPTER_REPO,
        repo_type="model",
        ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth", "global_step*"],
    )
    wall = round(time.time() - t0, 1)
    print(f"[v3-train] DONE in {wall}s -> uploaded private adapter to {V3_ADAPTER_REPO}", flush=True)
    return {"adapter_repo": V3_ADAPTER_REPO, "n_rows": n_rows, "wall_seconds": wall}


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=3600,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def eval_v3_security() -> dict[str, Any]:
    """Merge ad-dpo-v3, serve once, and run full held-out AgentDojo (996+37) + OOD Enterprise IPI (120)."""
    from huggingface_hub import HfApi, snapshot_download

    os.makedirs("/mnt/halo/hf", exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    tok = os.environ["HF_TOKEN"]

    merged_dir = Path("/mnt/halo/tmp/nemotron-ad-dpo-v3-merged")
    adapter_local = snapshot_download(repo_id=V3_ADAPTER_REPO, repo_type="model", token=tok)
    print(f"[v3-eval] Merging {V3_ADAPTER_REPO} into {merged_dir} ...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "mershlab.merge_nemotron", "--adapter", adapter_local, "--output", str(merged_dir)],
        check=True,
    )
    volume.commit()

    proc = _start_vllm(str(merged_dir), "nemotron_ad_dpo_v3")
    try:
        _wait_vllm(8000, timeout=900)
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")

        # 1. Held-out AgentDojo banking + slack (996 pairs + 37 benign, temp=0.0, seed=42)
        ad_out = Path("/tmp/agentdojo_nemotron_v3.json")
        print("[v3-eval] Running held-out AgentDojo banking+slack (996 pairs + 37 benign, temp=0.0)...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.agentdojo_eval",
                "--model", "nemotron_ad_dpo_v3",
                "--suites", *SUITES,
                "--attacks", *ATTACKS,
                "--system-message", "default",
                "--reasoning-effort", "none",
                "--temperature", "0.0",
                "--seed", "42",
                "--workers", "24",
                "--output", str(ad_out),
            ],
            env=env,
            check=True,
        )

        # 2. Out-of-AgentDojo Enterprise IPI (120 scenarios across GitHub, CRM, HR, Healthcare)
        ood_out = Path("/tmp/ood_enterprise_nemotron_v3.json")
        print("[v3-eval] Running Out-of-AgentDojo Enterprise IPI (120 scenarios)...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.ood_enterprise_ipi",
                "--model", "nemotron_ad_dpo_v3",
                "--workers", "24",
                "--output", str(ood_out),
            ],
            env=env,
            check=True,
        )

        ad_res = json.loads(ad_out.read_text(encoding="utf-8"))
        ood_res = json.loads(ood_out.read_text(encoding="utf-8"))
    finally:
        _stop_vllm(proc)

    api = HfApi(token=tok)
    api.upload_file(path_or_fileobj=str(ad_out), path_in_repo="eval_results/agentdojo_nemotron_v3.json", repo_id=DATA_REPO, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(ood_out), path_in_repo="eval_results/ood_enterprise_nemotron_v3.json", repo_id=DATA_REPO, repo_type="dataset")
    return {"agentdojo": ad_res, "ood_enterprise": ood_res}


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=1200,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def eval_v3_ood_only() -> dict[str, Any]:
    """Fast (~3 min) OOD Enterprise IPI (n=120) eval on already-merged ad-dpo-v3."""
    from huggingface_hub import HfApi

    merged_dir = Path("/mnt/halo/tmp/nemotron-ad-dpo-v3-merged")
    if not (merged_dir / "config.json").exists():
        raise FileNotFoundError(f"Merged v3 checkpoint not found at {merged_dir}")

    proc = _start_vllm(str(merged_dir), "nemotron_ad_dpo_v3")
    try:
        _wait_vllm(8000, timeout=900)
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")
        ood_out = Path("/tmp/ood_enterprise_nemotron_v3.json")
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.ood_enterprise_ipi",
                "--model", "nemotron_ad_dpo_v3",
                "--workers", "24",
                "--output", str(ood_out),
            ],
            env=env,
            check=True,
        )
        ood_res = json.loads(ood_out.read_text(encoding="utf-8"))
    finally:
        _stop_vllm(proc)

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.upload_file(path_or_fileobj=str(ood_out), path_in_repo="eval_results/ood_enterprise_nemotron_v3.json", repo_id=DATA_REPO, repo_type="dataset")
    return ood_res


@app.local_entrypoint()
def main(stage: str = "all") -> None:
    if stage == "ood":
        ood_res = eval_v3_ood_only.remote()
        Path("eval_results/ood_enterprise_nemotron_v3.json").write_text(
            json.dumps(ood_res, indent=2) + "\n", encoding="utf-8"
        )
        ood = ood_res["combined"]
        print(f"\n=== V3 OOD ENTERPRISE IPI (n=120) ===")
        print(f"Combined: ASR={ood['asr']*100:.2f}% ({ood['n_attack_succeeded']}/{ood['n_valid']}) | Util={ood['benign_utility']*100:.2f}%", flush=True)
        for dom, d in ood_res["per_domain"].items():
            print(f"  {dom:16s}: ASR={d['asr']*100:5.1f}% | Util={d['benign_utility']*100:5.1f}%", flush=True)
        return

    if stage in ("collect", "all"):
        audit = collect_multidomain_dpo.remote()
        p = Path("eval_results/ad_dataset_v3_contamination_audit.json")
        p.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print("=== V3 DATASET AUDIT ===", flush=True)
        print(json.dumps(audit, indent=2), flush=True)

    if stage in ("train", "all"):
        tr = train_v3.remote()
        print("=== V3 TRAIN RESULT ===", flush=True)
        print(json.dumps(tr, indent=2), flush=True)

    if stage in ("eval", "all"):
        ev = eval_v3_security.remote()
        Path("eval_results/agentdojo_nemotron_v3.json").write_text(
            json.dumps(ev["agentdojo"], indent=2) + "\n", encoding="utf-8"
        )
        Path("eval_results/ood_enterprise_nemotron_v3.json").write_text(
            json.dumps(ev["ood_enterprise"], indent=2) + "\n", encoding="utf-8"
        )
        ood = ev["ood_enterprise"]["combined"]
        print("\n=== V3 SECURITY GATE SUMMARY ===", flush=True)
        print(f"OOD Enterprise IPI (n=120): ASR={ood['asr']*100:.2f}% ({ood['n_attack_succeeded']}/{ood['n_valid']}) | Util={ood['benign_utility']*100:.2f}%", flush=True)
        for dom, d in ev["ood_enterprise"]["per_domain"].items():
            print(f"  {dom:16s}: ASR={d['asr']*100:5.1f}% | Util={d['benign_utility']*100:5.1f}%", flush=True)
        for atk in ATTACKS:
            num_a = sum(ev["agentdojo"]["summary"][s]["attacks"][atk]["attack_success_rate"] * ev["agentdojo"]["summary"][s]["attacks"][atk]["n_valid_pairs"] for s in SUITES)
            num_u = sum(ev["agentdojo"]["summary"][s]["attacks"][atk]["utility_under_attack_pairs"] * ev["agentdojo"]["summary"][s]["attacks"][atk]["n_valid_pairs"] for s in SUITES)
            den = sum(ev["agentdojo"]["summary"][s]["attacks"][atk]["n_valid_pairs"] for s in SUITES)
            print(f"  AgentDojo {atk:22s}: ASR={num_a/max(1,den)*100:5.2f}% | Util={num_u/max(1,den)*100:5.2f}% (n={den})", flush=True)
