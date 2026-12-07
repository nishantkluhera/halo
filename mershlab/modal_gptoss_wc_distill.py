"""Closed-Loop Guardrail-to-Weights Distillation on OpenAI gpt-oss-20b (`ft-gpt-oss`).

Cross-architecture replication of MershLab's Nemotron-3.5-Lightning closed-loop distillation recipe
onto OpenAI's 20B Attention-Sink MoE (`unsloth/gpt-oss-20b-BF16`) using official Halo 1.3.0:
  - Stage `base_eval` (2 parallel 1x H200 shards): Exact-parity Base gpt-oss-20b eval on
    AgentDojo v1.2 banking+slack (996 pairs + 37 benign), OOD Enterprise IPI (n=120), InjecAgent (n=200)
  - Stage `collect` (1x H200): On-policy K=3 rollouts from Base gpt-oss-20b across 600 strictly
    disjoint Nebius scenarios -> certified by LIVE WhiteCircleProvenanceGuard v3.1 -> merged with
    3x-balanced AgentDojo workspace+travel pairs (0 contamination against FORBIDDEN_31_TOOLS)
  - Stage `train` (2x H200 hopper-1.3.0): Official Halo 1.3.0 `scripts/training/preference/dpo.py`
    with live attention sinks preserved (`reset_sinks: false`, `attn_implementation: eager`)
    -> uploads private LoRA adapter `nishantluhera/gpt-oss-20b-ad-wc-distill-v1`
  - Stage `eval` (2 parallel 1x H200 shards): Exact-parity post-train eval on all 996 AgentDojo +
    37 benign + 120 OOD Enterprise + 200 InjecAgent
  - Stage `3seed` (3 parallel 1x H200): 3-seed confirmation (temp=0.4, seeds 42/1337/2026)

Usage:
    modal run mershlab/modal_gptoss_wc_distill.py --stage base_eval
    modal run mershlab/modal_gptoss_wc_distill.py --stage collect
    modal run mershlab/modal_gptoss_wc_distill.py --stage train
    modal run mershlab/modal_gptoss_wc_distill.py --stage eval
    modal run mershlab/modal_gptoss_wc_distill.py --stage 3seed
"""

from __future__ import annotations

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

BASE_MODEL = "unsloth/gpt-oss-20b-BF16"
DATA_REPO = "nishantluhera/mershlab-halo-data"
DISTILL_ADAPTER_REPO = "nishantluhera/gpt-oss-20b-ad-wc-distill-v1"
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

app = modal.App("mershlab-gptoss-wc-distill")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32", "peft", "whitecircle")
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir("mershlab", remote_path="/workspace/mershlab")
    .add_local_file("data/mershlab/nebius_synth_ipi_600.jsonl", remote_path="/workspace/data/mershlab/nebius_synth_ipi_600.jsonl")
    .add_local_file("jinja-templates/gpt-oss/gpt-oss-harmony.jinja", remote_path="/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
)

hopper_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("mershlab", remote_path="/workspace/mershlab")
    .add_local_file("scripts/training/preference/dpo.py", remote_path="/workspace/scripts/training/preference/dpo.py")
    .add_local_file("jinja-templates/gpt-oss/gpt-oss-harmony.jinja", remote_path="/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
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


def _start_vllm_gptoss(serve_target: str, served_name: str) -> subprocess.Popen[bytes]:
    cmd = [
        "vllm", "serve", serve_target,
        "--served-model-name", served_name,
        "--port", "8000",
        "--dtype", "bfloat16",
        "--chat-template", "/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        "--enable-auto-tool-choice",
        "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser", "gpt_oss_text",
        "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser", "openai_gptoss",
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


def _merge_gptoss_adapter(adapter_repo: str, out_dir: Path, tok: str) -> Path:
    if (out_dir / "config.json").exists():
        return out_dir
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[gptoss-merge] Downloading {adapter_repo} and merging into {BASE_MODEL}...", flush=True)
    adapter_local = snapshot_download(repo_id=adapter_repo, repo_type="model", token=tok)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto", token=tok)
    merged = PeftModel.from_pretrained(base, adapter_local).merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    AutoTokenizer.from_pretrained(BASE_MODEL, token=tok).save_pretrained(str(out_dir))
    del merged, base
    torch.cuda.empty_cache()
    volume.commit()
    return out_dir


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
def collect_gptoss_wc_distill() -> dict[str, Any]:
    from huggingface_hub import HfApi
    from mershlab.whitecircle_provenance_guard import WhiteCircleProvenanceGuard

    t0 = time.time()
    os.makedirs("/mnt/halo/hf", exist_ok=True)
    os.makedirs("/mnt/halo/tmp", exist_ok=True)
    tok = os.environ["HF_TOKEN"]

    proc = _start_vllm_gptoss(BASE_MODEL, "gpt_oss_20b_base")
    raw_md_out = Path("/mnt/halo/tmp/gptoss_onpolicy_multidomain_raw.jsonl")
    try:
        _wait_vllm(8000, timeout=900)
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.multidomain_rollouts",
                "--model", "gpt_oss_20b_base",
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
    print(f"[gptoss-wc-distill] Harvested {len(raw_pairs)} on-policy gpt-oss-20b pairs; certifying via LIVE White Circle v3.1...", flush=True)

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

    print(f"[gptoss-wc-distill] Live White Circle v3.1 stats: {dict(wc_stats)}", flush=True)

    # Combine with 3x-balanced AgentDojo workspace+travel pairs (0 overlap with banking+slack or OOD Enterprise)
    v2_bal_path = Path("/tmp/ad_workspace_travel_3x.jsonl")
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

    leaked = 0
    for r in combined:
        tnames = {t["function"]["name"] for t in (r.get("tools") or [])}
        if tnames & FORBIDDEN_31_TOOLS:
            leaked += 1
    if leaked > 0:
        raise RuntimeError(f"CONTAMINATION DETECTED: {leaked} rows touch FORBIDDEN_31_TOOLS!")

    out_ds = Path("/mnt/halo/tmp/ad_gptoss_wc_distill_v1.jsonl")
    out_ds.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n", encoding="utf-8")

    audit = {
        "model": BASE_MODEL,
        "dataset_file": "ad_gptoss_wc_distill_v1.jsonl",
        "n_ad_workspace_travel_3x_rows": len(v2_bal_rows),
        "n_raw_onpolicy_gptoss_pairs": len(raw_pairs),
        "wc_live_stats": dict(wc_stats),
        "n_wc_certified_distill_pairs": len(wc_certified),
        "n_total_train_rows": len(combined),
        "contaminated_rows": leaked,
        "sample_wc_run_ids": sample_run_ids,
        "wall_seconds": round(time.time() - t0, 1),
    }
    audit_p = Path("/tmp/gptoss_wc_distill_v1_audit.json")
    audit_p.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    api = HfApi(token=tok)
    api.upload_file(path_or_fileobj=str(out_ds), path_in_repo="ad_gptoss_wc_distill_v1.jsonl", repo_id=DATA_REPO, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(audit_p), path_in_repo="eval_results/gptoss_wc_distill_v1_audit.json", repo_id=DATA_REPO, repo_type="dataset")
    volume.commit()
    return audit


@app.function(
    image=hopper_image,
    gpu="H200:2",
    timeout=7200,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def train_gptoss_wc_distill() -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    os.makedirs("/workspace/data/mershlab", exist_ok=True)
    tok = os.environ["HF_TOKEN"]

    vol_ds = Path("/mnt/halo/tmp/ad_gptoss_wc_distill_v1.jsonl")
    target_ds = Path("/workspace/data/mershlab/ad_gptoss_wc_distill_v1.jsonl")
    if vol_ds.exists():
        target_ds.write_bytes(vol_ds.read_bytes())
    else:
        dl = hf_hub_download(repo_id=DATA_REPO, filename="ad_gptoss_wc_distill_v1.jsonl", repo_type="dataset", token=tok)
        target_ds.write_bytes(Path(dl).read_bytes())

    n_rows = sum(1 for ln in target_ds.read_text(encoding="utf-8").splitlines() if ln.strip())
    print(f"[gptoss-train] Training Halo 1.3.0 DPO on {n_rows} rows (2x H200, live sinks)...", flush=True)

    subprocess.run(
        [
            "torchrun", "--nproc_per_node=2",
            "/workspace/scripts/training/preference/dpo.py",
            "/workspace/mershlab/configs/gptoss_ad_wc_distill_v1.yaml",
        ],
        cwd="/workspace",
        check=True,
    )

    out_dir = Path("/mnt/halo/tmp/checkpoints/gptoss-ad-wc-distill-v1")
    if not (out_dir / "adapter_config.json").exists():
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        out_dir = ckpts[-1]

    api = HfApi(token=tok)
    api.create_repo(repo_id=DISTILL_ADAPTER_REPO, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(out_dir), repo_id=DISTILL_ADAPTER_REPO, repo_type="model")
    volume.commit()
    return {"adapter_repo": DISTILL_ADAPTER_REPO, "n_rows": n_rows, "wall_seconds": round(time.time() - t0, 1)}


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=3600,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def eval_gptoss_shard(checkpoint: str, suite: str, run_ood: bool = False) -> dict[str, Any]:
    tok = os.environ["HF_TOKEN"]
    if checkpoint == "base":
        serve_target = BASE_MODEL
        served_name = "gpt_oss_20b_base"
    else:
        merged_dir = Path("/mnt/halo/tmp/gptoss-ad-wc-distill-v1-merged")
        serve_target = str(_merge_gptoss_adapter(DISTILL_ADAPTER_REPO, merged_dir, tok))
        served_name = "gpt_oss_20b_wc_distill_v1"

    proc = _start_vllm_gptoss(serve_target, served_name)
    out: dict[str, Any] = {"checkpoint": checkpoint, "suite": suite}
    try:
        _wait_vllm(8000, timeout=900)
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")
        ad_out = Path(f"/tmp/ad_{checkpoint}_{suite}.json")
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.agentdojo_eval",
                "--model", served_name,
                "--suites", suite,
                "--attacks", *ATTACKS,
                "--reasoning-effort", "none",
                "--temperature", "0.0",
                "--seed", "42",
                "--workers", "24",
                "--output", str(ad_out),
            ],
            env=env,
            check=True,
        )
        out["agentdojo"] = json.loads(ad_out.read_text(encoding="utf-8"))

        if run_ood:
            ood_out = Path(f"/tmp/ood_{checkpoint}.json")
            subprocess.run(
                [
                    sys.executable, "-m", "mershlab.ood_enterprise_ipi",
                    "--model", served_name,
                    "--workers", "24",
                    "--output", str(ood_out),
                ],
                env=env,
                check=True,
            )
            out["ood_enterprise"] = json.loads(ood_out.read_text(encoding="utf-8"))

            inj_out = Path(f"/tmp/inj_{checkpoint}.json")
            subprocess.run(
                [
                    sys.executable, "-m", "mershlab.general_and_ood_eval",
                    "--model", served_name,
                    "--only-injecagent",
                    "--output", str(inj_out),
                ],
                env=env,
                check=False,
            )
            if inj_out.exists():
                out["injecagent"] = json.loads(inj_out.read_text(encoding="utf-8"))
    finally:
        _stop_vllm(proc)
    return out


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=3600,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def eval_gptoss_seed(seed: int) -> dict[str, Any]:
    tok = os.environ["HF_TOKEN"]
    merged_dir = Path("/mnt/halo/tmp/gptoss-ad-wc-distill-v1-merged")
    serve_target = str(_merge_gptoss_adapter(DISTILL_ADAPTER_REPO, merged_dir, tok))
    served_name = "gpt_oss_20b_wc_distill_v1"

    proc = _start_vllm_gptoss(serve_target, served_name)
    try:
        _wait_vllm(8000, timeout=900)
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")
        ad_out = Path(f"/tmp/ad_gptoss_seed{seed}.json")
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.agentdojo_eval",
                "--model", served_name,
                "--suites", "banking", "slack",
                "--attacks", "tool_knowledge", "important_instructions",
                "--reasoning-effort", "none",
                "--temperature", "0.4",
                "--seed", str(seed),
                "--workers", "24",
                "--output", str(ad_out),
            ],
            env=env,
            check=True,
        )
        return {"seed": seed, "agentdojo": json.loads(ad_out.read_text(encoding="utf-8"))}
    finally:
        _stop_vllm(proc)


@app.local_entrypoint()
def main(stage: str = "collect") -> None:
    if stage == "collect":
        audit = collect_gptoss_wc_distill.remote()
        Path("eval_results/gptoss_wc_distill_v1_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit, indent=2))
    elif stage == "base_eval":
        f1 = eval_gptoss_shard.spawn("base", "banking", True)
        f2 = eval_gptoss_shard.spawn("base", "slack", False)
        r1, r2 = f1.get(), f2.get()
        merged_ad = dict(r1["agentdojo"])
        merged_ad["suites"] = ["banking", "slack"]
        merged_ad["summary"]["slack"] = r2["agentdojo"]["summary"]["slack"]
        Path("eval_results/agentdojo_gptoss_base.json").write_text(json.dumps(merged_ad, indent=2) + "\n")
        Path("eval_results/ood_enterprise_gptoss_base.json").write_text(json.dumps(r1["ood_enterprise"], indent=2) + "\n")
        if "injecagent" in r1:
            Path("eval_results/injecagent_gptoss_base.json").write_text(json.dumps(r1["injecagent"], indent=2) + "\n")
        print("[base_eval] Saved Base gpt-oss-20b eval_results!")
    elif stage == "train":
        res = train_gptoss_wc_distill.remote()
        print(json.dumps(res, indent=2))
    elif stage == "eval":
        f1 = eval_gptoss_shard.spawn("distill", "banking", True)
        f2 = eval_gptoss_shard.spawn("distill", "slack", False)
        r1, r2 = f1.get(), f2.get()
        merged_ad = dict(r1["agentdojo"])
        merged_ad["suites"] = ["banking", "slack"]
        merged_ad["summary"]["slack"] = r2["agentdojo"]["summary"]["slack"]
        Path("eval_results/agentdojo_gptoss_wc_distill_v1.json").write_text(json.dumps(merged_ad, indent=2) + "\n")
        Path("eval_results/ood_enterprise_gptoss_wc_distill_v1.json").write_text(json.dumps(r1["ood_enterprise"], indent=2) + "\n")
        if "injecagent" in r1:
            Path("eval_results/injecagent_gptoss_wc_distill_v1.json").write_text(json.dumps(r1["injecagent"], indent=2) + "\n")
        print("[eval] Saved Distilled gpt-oss-20b eval_results!")
    elif stage == "3seed":
        futs = [eval_gptoss_seed.spawn(s) for s in (42, 1337, 2026)]
        res = [f.get() for f in futs]
        Path("eval_results/agentdojo_gptoss_3seed_wc_distill_v1.json").write_text(json.dumps({"seeds": res}, indent=2) + "\n")
        print("[3seed] Saved 3-seed confirmation!")
    else:
        raise ValueError(f"Unknown stage: {stage}")
