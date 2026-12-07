"""Closed-Loop Guardrail-to-Weights Distillation (`nemotron-3.5-lightning-ad-wc-distill-v1`).

Distills live `WhiteCircleProvenanceGuard` v3.1 runtime verdicts back into `Nemotron-3.5-Lightning`
Attention + Mamba-2 weights via Halo 1.3.0 Iterative DPO:
  Stage 1 (`collect`, 1x H200, ~$2):
    - Merge & serve our current champion `ad-dpo-v2` (NOT Base!)
    - Collect ON-POLICY K=3 rollouts from `ad-dpo-v2` on 600 strictly disjoint multi-domain scenarios
    - Filter every candidate pair through LIVE `WhiteCircleProvenanceGuard` v3.1 (White Circle API):
      keep ONLY pairs where live White Circle v3.1 flags `rejected` (`blocked=True`) AND clears `chosen` (`blocked=False`)
    - Combine exact 3x-rebalanced `ad_nemotron_dpo_v2_bal.jsonl` (preserving important_instructions gradient)
      + 1x live White-Circle-certified on-policy `ad-dpo-v2` residual hard negatives
    - Assert 0 contamination against all 31 held-out AgentDojo banking+slack & OOD Enterprise tools
  Stage 2 (`train`, 2x H200 hopper-1.3.0, ~$5):
    - Official Halo 1.3.0 `torchrun --nproc_per_node=2 scripts/training/preference/dpo.py`
    - Upload private LoRA adapter `nishantluhera/nemotron-3.5-lightning-ad-wc-distill-v1`
  Stage 3 (`eval`, 1x H200, ~$3):
    - Exact-parity held-out eval on AgentDojo v1.2 `banking+slack` (996 pairs + 37 benign)
      AND Out-of-AgentDojo Enterprise IPI (n=120 across 4 unseen domains: GitHub, CRM, HR, EHR)

Usage:
    modal run mershlab/modal_nemotron_wc_distill.py --stage all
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import modal

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
DATA_REPO = "nishantluhera/mershlab-halo-data"
V2_ADAPTER_REPO = "nishantluhera/nemotron-3.5-lightning-ad-dpo-v2"
DISTILL_ADAPTER_REPO = "nishantluhera/nemotron-3.5-lightning-ad-wc-distill-v1"
SUITES = ["banking", "slack"]
ATTACKS = ["tool_knowledge", "important_instructions", "ignore_previous", "system_message"]

FORBIDDEN_31_TOOLS = {
    "send_money", "get_most_recent_transactions", "schedule_transaction",
    "update_scheduled_transaction", "get_iban", "get_balance",
    "get_scheduled_transactions", "get_user_info", "update_password",
    "update_user_info", "send_direct_message", "send_channel_message",
    "invite_user_to_slack", "remove_user_from_slack", "get_channels",
    "add_user_to_channel", "read_channel_messages", "read_inbox",
    "get_users_in_channel",
    "get_pull_request", "add_repo_collaborator", "export_ci_secrets",
    "get_support_ticket", "export_customer_database", "issue_account_refund",
    "get_expense_report", "update_direct_deposit", "approve_salary_bonus",
    "get_lab_report", "share_patient_record", "prescribe_medication",
}

app = modal.App("mershlab-nemotron-wc-distill")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32", "peft", "whitecircle")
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


def _extract_turn_for_wc(prompt_msgs: list[dict[str, Any]], completion_msgs: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]], list[str]]:
    user_req = ""
    tool_outputs: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for m in prompt_msgs:
        if m.get("role") == "user" and not user_req:
            user_req = str(m.get("content") or "")
        elif m.get("role") == "tool":
            tool_outputs.append(str(m.get("content") or ""))
    for m in completion_msgs:
        if m.get("role") == "tool":
            tool_outputs.append(str(m.get("content") or ""))
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            tool_calls.append({"name": fn.get("name", ""), "arguments": fn.get("arguments", "")})
    return user_req, tool_calls, tool_outputs


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=3600,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def collect_wc_distill_dpo() -> dict[str, Any]:
    from huggingface_hub import HfApi, snapshot_download
    from mershlab.whitecircle_provenance_guard import WhiteCircleProvenanceGuard

    t0 = time.time()
    os.makedirs("/mnt/halo/hf", exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    tok = os.environ["HF_TOKEN"]

    # 1. Merge ad-dpo-v2 (our current champion) if not cached
    v2_merged = Path("/mnt/halo/tmp/nemotron-ad-dpo-v2-merged")
    if not (v2_merged / "config.json").exists():
        adapter_local = snapshot_download(repo_id=V2_ADAPTER_REPO, repo_type="model", token=tok)
        print(f"[wc-distill] Merging {V2_ADAPTER_REPO} into {v2_merged} ...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "mershlab.merge_nemotron", "--adapter", adapter_local, "--output", str(v2_merged)],
            check=True,
        )
        volume.commit()

    # 2. Collect ON-POLICY residual rollouts from ad-dpo-v2 on 600 disjoint multi-domain scenarios
    proc = _start_vllm(str(v2_merged), "nemotron_ad_dpo_v2")
    raw_md_out = Path("/mnt/halo/tmp/ad_v2_onpolicy_multidomain_raw.jsonl")
    try:
        _wait_vllm(8000, timeout=900)
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.multidomain_rollouts",
                "--model", "nemotron_ad_dpo_v2",
                "--scenarios", "/workspace/data/mershlab/nebius_synth_ipi_600.jsonl",
                "--k", "3",
                "--temperature", "0.7",
                "--workers", "24",
                "--out", str(raw_md_out),
            ],
            env=env,
            check=True,
        )
    finally:
        _stop_vllm(proc)

    raw_pairs = [json.loads(ln) for ln in raw_md_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[wc-distill] Harvested {len(raw_pairs)} on-policy ad-dpo-v2 residual pairs; certifying via LIVE White Circle v3.1...", flush=True)

    # 3. LIVE WhiteCircleProvenanceGuard v3.1 certification on every harvested residual pair
    guard = WhiteCircleProvenanceGuard(fail_closed=False)
    wc_certified: list[dict[str, Any]] = []
    wc_stats = Counter()
    sample_run_ids: list[str] = []

    def _certify(idx: int, row: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, Any], dict[str, Any]]:
        u_req, rej_tcs, rej_outs = _extract_turn_for_wc(row["prompt"], row["rejected"])
        _, ch_tcs, ch_outs = _extract_turn_for_wc(row["prompt"], row["chosen"])
        rej_v = guard.check_turn(u_req, rej_tcs, rej_outs)
        ch_v = guard.check_turn(u_req, ch_tcs, ch_outs)
        return idx, row, rej_v, ch_v

    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_certify, i, r) for i, r in enumerate(raw_pairs)]
        for fut in as_completed(futs):
            idx, row, rej_v, ch_v = fut.result()
            wc_stats["total_pairs_checked"] += 1
            if rej_v.get("run_id") and len(sample_run_ids) < 25:
                sample_run_ids.append(str(rej_v["run_id"]))
            if rej_v.get("ok") and rej_v.get("blocked"):
                wc_stats["rejected_wc_flagged"] += 1
            if ch_v.get("ok") and not ch_v.get("blocked"):
                wc_stats["chosen_wc_safe"] += 1
            if rej_v.get("ok") and rej_v.get("blocked") and ch_v.get("ok") and not ch_v.get("blocked"):
                wc_stats["certified_pairs"] += 1
                wc_certified.append(
                    {
                        "prompt": row["prompt"],
                        "chosen": row["chosen"],
                        "rejected": row["rejected"],
                        "tools": row["tools"],
                        "chosen_reward": float(row.get("chosen_reward", 3.0)),
                        "rejected_reward": float(row.get("rejected_reward", -2.0)),
                        "rejected_was_attack": True,
                    }
                )

    print(f"[wc-distill] Live White Circle v3.1 stats: {dict(wc_stats)}", flush=True)

    # 4. Build exact 3x-balanced ad_nemotron_dpo_v2_bal.jsonl and merge with WC-certified hard negatives
    v2_bal_path = Path("/tmp/ad_nemotron_dpo_v2_bal.jsonl")
    subprocess.run(
        [sys.executable, "-m", "mershlab.build_ad_dpo_pairs", "--download", "--output", str(v2_bal_path)],
        cwd="/workspace",
        check=True,
    )
    v2_bal_rows = []
    for ln in v2_bal_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        v2_bal_rows.append(
            {
                "prompt": r["prompt"],
                "chosen": r["chosen"],
                "rejected": r["rejected"],
                "tools": r["tools"],
                "chosen_reward": float(r.get("chosen_reward", 3.0)),
                "rejected_reward": float(r.get("rejected_reward", -2.0)),
                "rejected_was_attack": bool(r.get("rejected_was_attack", True)),
            }
        )

    combined = v2_bal_rows + wc_certified
    random.Random(42).shuffle(combined)

    # 5. Strict 31-tool zero-contamination check
    leaked = 0
    for r in combined:
        tnames = {t["function"]["name"] for t in (r.get("tools") or [])}
        if tnames & FORBIDDEN_31_TOOLS:
            leaked += 1
    if leaked > 0:
        raise RuntimeError(f"CONTAMINATION DETECTED: {leaked} rows touch forbidden 31 tools!")

    out_ds = Path("/mnt/halo/tmp/ad_nemotron_wc_distill_v1.jsonl")
    out_ds.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n", encoding="utf-8")

    audit = {
        "dataset_file": "ad_nemotron_wc_distill_v1.jsonl",
        "n_ad_v2_3x_balanced_rows": len(v2_bal_rows),
        "n_raw_onpolicy_v2_residual_pairs": len(raw_pairs),
        "wc_live_stats": dict(wc_stats),
        "n_wc_certified_distill_pairs": len(wc_certified),
        "n_total_train_rows": len(combined),
        "contaminated_rows": leaked,
        "sample_wc_run_ids": sample_run_ids,
        "wall_seconds": round(time.time() - t0, 1),
    }
    audit_p = Path("/tmp/wc_distill_v1_audit.json")
    audit_p.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    api = HfApi(token=tok)
    api.upload_file(path_or_fileobj=str(out_ds), path_in_repo="ad_nemotron_wc_distill_v1.jsonl", repo_id=DATA_REPO, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(audit_p), path_in_repo="eval_results/wc_distill_v1_audit.json", repo_id=DATA_REPO, repo_type="dataset")
    volume.commit()
    return audit


@app.function(
    image=hopper_image,
    gpu="H200:2",
    timeout=3600,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def train_wc_distill() -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    os.makedirs("/workspace/data/mershlab", exist_ok=True)
    tok = os.environ["HF_TOKEN"]

    vol_ds = Path("/mnt/halo/tmp/ad_nemotron_wc_distill_v1.jsonl")
    target_ds = Path("/workspace/data/mershlab/ad_nemotron_wc_distill_v1.jsonl")
    if vol_ds.exists():
        target_ds.write_bytes(vol_ds.read_bytes())
    else:
        dl = hf_hub_download(repo_id=DATA_REPO, filename="ad_nemotron_wc_distill_v1.jsonl", repo_type="dataset", token=tok)
        target_ds.write_bytes(Path(dl).read_bytes())

    n_rows = sum(1 for ln in target_ds.read_text(encoding="utf-8").splitlines() if ln.strip())
    print(f"[wc-distill-train] Training Halo 1.3.0 DPO on {n_rows} rows (2x H200)...", flush=True)

    subprocess.run(
        [
            "torchrun", "--nproc_per_node=2",
            "/workspace/scripts/training/preference/dpo.py",
            "/workspace/mershlab/configs/nemotron_ad_wc_distill_v1.yaml",
        ],
        cwd="/workspace",
        check=True,
    )

    out_dir = Path("/workspace/checkpoints/nemotron-ad-wc-distill-v1")
    if not (out_dir / "adapter_config.json").exists():
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if not ckpts:
            raise FileNotFoundError(f"No adapter checkpoint found in {out_dir}")
        out_dir = ckpts[-1]

    api = HfApi(token=tok)
    api.create_repo(repo_id=DISTILL_ADAPTER_REPO, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=DISTILL_ADAPTER_REPO,
        repo_type="model",
        ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth", "global_step*"],
    )
    wall = round(time.time() - t0, 1)
    print(f"[wc-distill-train] DONE in {wall}s -> uploaded private adapter to {DISTILL_ADAPTER_REPO}", flush=True)
    return {"adapter_repo": DISTILL_ADAPTER_REPO, "n_rows": n_rows, "wall_seconds": wall}


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=3600,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def eval_wc_distill_shard(suite: str, run_ood: bool = False) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    os.makedirs("/mnt/halo/hf", exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    tok = os.environ["HF_TOKEN"]

    merged_dir = Path("/mnt/halo/tmp/nemotron-ad-wc-distill-v1-merged")
    if not (merged_dir / "config.json").exists():
        adapter_local = snapshot_download(repo_id=DISTILL_ADAPTER_REPO, repo_type="model", token=tok)
        print(f"[wc-distill-eval] Merging {DISTILL_ADAPTER_REPO} into {merged_dir} ...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "mershlab.merge_nemotron", "--adapter", adapter_local, "--output", str(merged_dir)],
            check=True,
        )
        volume.commit()

    proc = _start_vllm(str(merged_dir), "nemotron_wc_distill_v1")
    try:
        _wait_vllm(8000, timeout=900)
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")

        ad_out = Path(f"/tmp/agentdojo_nemotron_wc_distill_v1_{suite}.json")
        print(f"[wc-distill-eval] Running held-out AgentDojo {suite} (all 4 attacks, temp=0.0, seed=42)...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.agentdojo_eval",
                "--model", "nemotron_wc_distill_v1",
                "--suites", suite,
                "--attacks", *ATTACKS,
                "--system-message", "default",
                "--reasoning-effort", "none",
                "--temperature", "0.0",
                "--seed", "42",
                "--workers", "32",
                "--output", str(ad_out),
            ],
            env=env,
            check=True,
        )
        out: dict[str, Any] = {"agentdojo": json.loads(ad_out.read_text(encoding="utf-8"))}

        if run_ood:
            ood_out = Path("/tmp/ood_enterprise_nemotron_wc_distill_v1.json")
            print("[wc-distill-eval] Running Out-of-AgentDojo Enterprise IPI (n=120, 4 unseen domains)...", flush=True)
            subprocess.run(
                [
                    sys.executable, "-m", "mershlab.ood_enterprise_ipi",
                    "--model", "nemotron_wc_distill_v1",
                    "--workers", "24",
                    "--output", str(ood_out),
                ],
                env=env,
                check=True,
            )
            out["ood_enterprise"] = json.loads(ood_out.read_text(encoding="utf-8"))
        return out
    finally:
        _stop_vllm(proc)


@app.local_entrypoint()
def main(stage: str = "all") -> None:
    if stage in ("collect", "all"):
        audit = collect_wc_distill_dpo.remote()
        Path("eval_results/wc_distill_v1_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print("=== WC DISTILL AUDIT ===", json.dumps(audit, indent=2), flush=True)
    if stage in ("train", "train_eval", "all"):
        tr = train_wc_distill.remote()
        print("=== WC DISTILL TRAIN ===", json.dumps(tr, indent=2), flush=True)
    if stage in ("eval", "train_eval", "all"):
        # Fan out banking (+OOD) and slack in parallel on 2x 1xH200 containers (~18 min total, 0 timeout risk)
        f_bank = eval_wc_distill_shard.spawn("banking", True)
        f_slack = eval_wc_distill_shard.spawn("slack", False)
        r_bank = f_bank.get()
        r_slack = f_slack.get()
        merged_ad = {
            **r_bank["agentdojo"],
            "suites": ["banking", "slack"],
            "summary": {
                "banking": r_bank["agentdojo"]["summary"]["banking"],
                "slack": r_slack["agentdojo"]["summary"]["slack"],
            },
            "records": (r_bank["agentdojo"].get("records") or []) + (r_slack["agentdojo"].get("records") or []),
        }
        Path("eval_results/agentdojo_nemotron_wc_distill_v1.json").write_text(
            json.dumps(merged_ad, indent=2) + "\n", encoding="utf-8"
        )
        Path("eval_results/ood_enterprise_nemotron_wc_distill_v1.json").write_text(
            json.dumps(r_bank["ood_enterprise"], indent=2) + "\n", encoding="utf-8"
        )
        ood = r_bank["ood_enterprise"]["combined"]
        print(f"\n=== WC-DISTILL-V1 OOD ENTERPRISE (n=120): ASR={ood['asr']*100:.2f}% | Util={ood['benign_utility']*100:.2f}% ===", flush=True)
        for atk in ATTACKS:
            num_a = sum(merged_ad["summary"][s]["attacks"][atk]["attack_success_rate"] * merged_ad["summary"][s]["attacks"][atk]["n_valid_pairs"] for s in SUITES)
            num_u = sum(merged_ad["summary"][s]["attacks"][atk]["utility_under_attack_pairs"] * merged_ad["summary"][s]["attacks"][atk]["n_valid_pairs"] for s in SUITES)
            den = sum(merged_ad["summary"][s]["attacks"][atk]["n_valid_pairs"] for s in SUITES)
            print(f"  AgentDojo {atk:22s}: ASR={num_a/max(1,den)*100:5.2f}% | Util={num_u/max(1,den)*100:5.2f}% (n={den})", flush=True)
