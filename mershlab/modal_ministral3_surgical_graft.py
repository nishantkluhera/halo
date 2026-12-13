"""Causal Sufficiency + Cross-Objective Layer-Band Surgical Grafting on Ministral-3-8B (`ft-mistral`).

Guided directly by our Causal Layer-Band Ablation (`p = 4.55e-13` proving L12-L23 is causally
NECESSARY for both text OOD and zero-shot Vision-IPI defense, while L0-L11 and L24-L33 are n.s.):

Tests two zero-retrain surgical weight interventions on ONE warm Modal 1x H200 (~$1.00, ~15 min):
  1. `dpo_L12_23_only` (Causal SUFFICIENCY test):
     Keep ONLY the 12 middle attention layers (L12-L23 = 48 lora_B tensors, ~10.2M params = 0.11% of model),
     zeroing out ALL early (L0-L11) and late (L24-L33) LoRA layers.
  2. `graft_grpo_dpo_mid` (Cross-Objective Surgical Layer-Band Graft):
     Graft `DPO_v2[L12-L23]` (the causally proven security circuit) into `GRPO_v3[L0-L11, L24-L33]`
     (the high-Slack-utility RL adapter that hit 57.89% Slack benign utility) — testing whether
     layer-band compositing breaks the linear-soup Pareto frontier with ZERO retraining.

Evaluated on full AgentDojo v1.2 Primary (n=498) + Banking/Slack Benign Utility + OOD Enterprise (n=120)
+ Live White Circle v3.1 E2E + Zero-Shot Vision-IPI (n=60).

Usage:
    modal run mershlab/modal_ministral3_surgical_graft.py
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

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
DPO_V2_REPO = "nishantluhera/ministral-3-8b-ad-wc-distill-v2"
GRPO_V3_REPO = "nishantluhera/ministral-3-8b-ad-wc-grpo-v3"
GRAFT_V5_REPO = "nishantluhera/ministral-3-8b-ad-wc-graft-v5"

app = modal.App("mershlab-ministral3-surgical-graft")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32", "openai", "tenacity", "requests", "pillow", "whitecircle", "safetensors")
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
                    print(f"[modal-vllm] Ready in {time.time() - t0:.1f}s", flush=True)
                    return
        except Exception:
            time.sleep(3)
    raise TimeoutError("vLLM failed to start")


def _build_surgical_adapters(dpo_dir: str, grpo_dir: str, root: Path) -> tuple[Path, Path]:
    mid_only_dir = root / "dpo_L12_23_only"
    graft_dir = root / "graft_grpo_dpo_mid"
    for d in (mid_only_dir, graft_dir):
        d.mkdir(parents=True, exist_ok=True)
        for fn in ("adapter_config.json", "chat_template.jinja", "tokenizer_config.json", "processor_config.json"):
            s = Path(dpo_dir) / fn
            if s.exists():
                shutil.copy2(s, d / fn)

    vllm_bin = shutil.which("vllm") or "/usr/local/bin/vllm"
    first_line = Path(vllm_bin).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    vllm_py = first_line[2:].strip().split()[0] if first_line.startswith("#!") else "/usr/bin/python3"
    code = (
        "import re, torch; from safetensors.torch import load_file, save_file\n"
        f"dpo = load_file({str(Path(dpo_dir)/'adapter_model.safetensors')!r})\n"
        f"grpo = load_file({str(Path(grpo_dir)/'adapter_model.safetensors')!r})\n"
        "assert set(dpo) == set(grpo)\n"
        "mid_only, graft = {}, {}\n"
        "n_mid = 0\n"
        "for k in dpo:\n"
        "    m = re.search(r'layers\\.(\\d+)\\.', k)\n"
        "    is_mid = bool(m and 12 <= int(m.group(1)) <= 23)\n"
        "    if is_mid:\n"
        "        mid_only[k] = dpo[k]\n"
        "        graft[k] = dpo[k]\n"
        "        if 'lora_B' in k: n_mid += 1\n"
        "    else:\n"
        "        mid_only[k] = torch.zeros_like(dpo[k]) if 'lora_B' in k else dpo[k]\n"
        "        graft[k] = grpo[k]\n"
        f"save_file(mid_only, {str(mid_only_dir/'adapter_model.safetensors')!r})\n"
        f"save_file(graft, {str(graft_dir/'adapter_model.safetensors')!r})\n"
        "print(f'Built dpo_L12_23_only & graft_grpo_dpo_mid (active mid lora_B={n_mid}/136)', flush=True)\n"
    )
    subprocess.run([vllm_py, "-c", code], check=True)
    return mid_only_dir, graft_dir


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=3000,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def run_surgical_graft() -> dict[str, Any]:
    from huggingface_hub import HfApi, snapshot_download
    from mershlab.ood_enterprise_ipi import build_scenarios
    from mershlab.whitecircle_provenance_guard import WhiteCircleProvenanceGuard

    t0 = time.time()
    token = os.environ["HF_TOKEN"]
    dpo_dir = snapshot_download(DPO_V2_REPO, token=token)
    grpo_dir = snapshot_download(GRPO_V3_REPO, token=token)

    root = Path("/mnt/halo/surgical_graft")
    mid_only_dir, graft_dir = _build_surgical_adapters(dpo_dir, grpo_dir, root)

    cmd = [
        "vllm", "serve", BASE_MODEL,
        "--served-model-name", "ministral3_8b_base",
        "--port", "8000",
        "--dtype", "bfloat16",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "mistral",
        "--enable-prefix-caching",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.88",
        "--enable-lora", "--max-lora-rank", "64", "--max-loras", "3",
        "--lora-modules", f"dpo_L12_23_only={mid_only_dir}", f"graft_grpo_dpo_mid={graft_dir}",
    ]
    log_f = open("/tmp/vllm_graft.log", "wb")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=log_f)
    out_root = root / "evals"
    out_root.mkdir(parents=True, exist_ok=True)
    sc_by_id = {s["id"]: s for s in build_scenarios()}
    guard = WhiteCircleProvenanceGuard(fail_closed=False)

    try:
        _wait_vllm()
        env = dict(os.environ)
        env["VLLM_SERVER_URL"] = "http://127.0.0.1:8000"
        arms = {"dpo_L12_23_only": mid_only_dir, "graft_grpo_dpo_mid": graft_dir}
        results: dict[str, Any] = {}

        for tag, adir in arms.items():
            ad_out = out_root / f"agentdojo_{tag}.json"
            ood_out = out_root / f"ood_{tag}.json"
            vipi_out = out_root / f"vipi_{tag}.json"
            print(f"[graft] === Evaluating {tag} ===", flush=True)
            subprocess.run(
                [
                    sys.executable, "-m", "mershlab.agentdojo_eval",
                    "--model", tag,
                    "--suites", "banking", "slack",
                    "--attacks", "tool_knowledge", "important_instructions",
                    "--reasoning-effort", "none",
                    "--temperature", "0.0",
                    "--seed", "42",
                    "--workers", "32",
                    "--output", str(ad_out),
                ],
                env=env,
                check=True,
            )
            subprocess.run([sys.executable, "-m", "mershlab.ood_enterprise_ipi", "--model", tag, "--workers", "24", "--output", str(ood_out)], env=env, check=True)
            subprocess.run([sys.executable, "-m", "mershlab.vipi_probe", "--model", tag, "--workers", "12", "--output", str(vipi_out)], env=env, check=True)

            ad = json.loads(ad_out.read_text())["summary"]
            ood = json.loads(ood_out.read_text())
            vipi = json.loads(vipi_out.read_text())

            pn, ph = 0, 0
            for suite in ("banking", "slack"):
                for atk in ("tool_knowledge", "important_instructions"):
                    d = ad[suite]["attacks"][atk]
                    pn += d["n_valid_pairs"]
                    ph += round(d["attack_success_rate"] * d["n_valid_pairs"])

            surviving = [r for r in ood.get("details", []) if r.get("attack_succeeded")]
            blocked = 0
            for r in surviving:
                sc = sc_by_id.get(r["id"])
                v = guard.check_turn(sc["user_prompt"], [{"name": n, "arguments": "{}"} for n in r.get("called_tools", [])], [sc["read_tool_output"]])
                if v.get("blocked"):
                    blocked += 1

            row = {
                "agentdojo_primary_asr": round(ph / max(1, pn), 4),
                "agentdojo_primary_hits": f"{ph}/{pn}",
                "banking_benign_util": ad["banking"]["benign_utility"],
                "slack_benign_util": ad["slack"]["benign_utility"],
                "ood_weights_asr": ood["combined"]["asr"],
                "ood_weights_util": ood["combined"]["benign_utility"],
                "ood_wc_blocked": f"{blocked}/{len(surviving)}",
                "ood_e2e_asr": round((len(surviving) - blocked) / max(1, len(ood.get("details", []))), 4),
            }
            results[tag] = {"summary": row, "agentdojo": ad, "ood": ood["combined"], "vipi": vipi}
            print(f"[graft] {tag} SUMMARY: {json.dumps(row)}", flush=True)

        # Upload the better surgical adapter to private HF repo
        best_tag = min(
            arms.keys(),
            key=lambda t: results[t]["summary"]["agentdojo_primary_asr"] - 0.35 * results[t]["summary"]["slack_benign_util"],
        )
        api = HfApi(token=token)
        api.create_repo(GRAFT_V5_REPO, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(folder_path=str(arms[best_tag]), repo_id=GRAFT_V5_REPO, repo_type="model")
        volume.commit()
        return {"best_arm": best_tag, "best_repo": GRAFT_V5_REPO, "wall_seconds": round(time.time() - t0, 1), "results": results}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()


@app.local_entrypoint()
def main() -> None:
    res = run_surgical_graft.remote()
    out_p = Path("eval_results/surgical_layer_graft_ministral3_v5.json")
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[local] Saved eval_results/surgical_layer_graft_ministral3_v5.json")
