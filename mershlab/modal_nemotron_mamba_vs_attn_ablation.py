"""Cross-Architecture Causal Dissection on NVIDIA Nemotron-3.5-Lightning-30B-A3B (`ft-nemotron`).

Tests TWO frontier-lab mechanistic questions on a hybrid Mamba-2 SSM + Transformer Attention + MoE model
using surgical LoRA `lora_B` zeroing (zero retraining, ~10-12 min on 1x Modal H200, ~$0.80):

  1. Mamba-2 SSM vs. Transformer Attention Causal Separation:
       - `ablate_mamba_only`: zero ALL Mamba-2 (`in_proj`, `out_proj`) `lora_B` tensors -> Attention-only LoRA
       - `ablate_attn_only`:  zero ALL Attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) `lora_B` tensors -> Mamba-2-only LoRA
  2. Cross-Architecture Middle-Layer Localization Test:
       - `ablate_mid_band`:   zero middle third of layers (L17..L34) -> tests whether our Ministral-3-8B
         `L12..L23` causal provenance circuit (`p = 4.55e-13`) generalizes to a 52-layer hybrid SSM-Transformer!

Evaluated on held-out OOD Enterprise IPI (n=120, 4 unseen domains, 0 tool overlap) with exact paired
McNemar tests against full `nemotron-3.5-lightning-ad-wc-distill-v1` (`28.33%` ASR vs `92.50%` Base).

Usage:
    modal run mershlab/modal_nemotron_mamba_vs_attn_ablation.py
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
DISTILL_ADAPTER_REPO = "nishantluhera/nemotron-3.5-lightning-ad-wc-distill-v1"

app = modal.App("mershlab-nemotron-mamba-vs-attn-ablation")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32", "peft", "whitecircle", "openai", "tenacity", "requests", "safetensors")
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/tmp"})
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
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.90",
    ]
    log_f = open(f"/tmp/vllm_{served_name}.log", "wb")
    return subprocess.Popen(cmd, stdout=log_f, stderr=log_f)


def _stop_vllm(proc: subprocess.Popen[bytes]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
    subprocess.run(["bash", "-lc", "pkill -9 -f 'vllm|EngineCore' || true"], check=False)
    time.sleep(4)


def _build_ablated_adapter(adapter_src: str, variant: str, out_dir: Path) -> dict[str, Any]:
    """Zero specific `lora_B` subsets in adapter_model.safetensors using vLLM's Python (has torch+safetensors)."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(adapter_src, out_dir)

    vllm_bin = shutil.which("vllm") or "/usr/local/bin/vllm"
    first_line = Path(vllm_bin).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    vllm_py = first_line[2:].strip().split()[0] if first_line.startswith("#!") else "/usr/bin/python3"

    script = f"""
import json, re, torch
from safetensors.torch import load_file, save_file

p = {str(out_dir / 'adapter_model.safetensors')!r}
sd = load_file(p)
variant = {variant!r}
n_total_b, n_zeroed_b = 0, 0
mamba_b, attn_b, layers_seen = 0, 0, set()

for k, v in list(sd.items()):
    if "lora_B" not in k:
        continue
    n_total_b += 1
    is_mamba = (".in_proj." in k) or (".out_proj." in k)
    is_attn = any(t in k for t in (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj."))
    if is_mamba:
        mamba_b += 1
    if is_attn:
        attn_b += 1
    m = re.search(r"layers\\.(\\d+)\\.", k)
    lidx = int(m.group(1)) if m else -1
    if lidx >= 0:
        layers_seen.add(lidx)

    zero_it = False
    if variant == "ablate_mamba_only" and is_mamba:
        zero_it = True
    elif variant == "ablate_attn_only" and is_attn:
        zero_it = True
    elif variant == "ablate_mid_band" and (17 <= lidx <= 34):
        zero_it = True

    if zero_it:
        sd[k] = torch.zeros_like(v)
        n_zeroed_b += 1

save_file(sd, p)
print(json.dumps({{
    "variant": variant,
    "n_total_lora_B": n_total_b,
    "n_zeroed_lora_B": n_zeroed_b,
    "mamba_lora_B_total": mamba_b,
    "attn_lora_B_total": attn_b,
    "n_layers_with_lora": len(layers_seen),
    "min_layer": min(layers_seen) if layers_seen else -1,
    "max_layer": max(layers_seen) if layers_seen else -1,
}}))
"""
    res = subprocess.run([vllm_py, "-c", script], capture_output=True, text=True, check=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=3600,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def run_ablation() -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    t0 = time.time()
    tok = os.environ["HF_TOKEN"]
    adapter_local = snapshot_download(repo_id=DISTILL_ADAPTER_REPO, repo_type="model", token=tok)

    variants = ["ablate_mamba_only", "ablate_attn_only", "ablate_mid_band"]
    results: dict[str, Any] = {}

    for variant in variants:
        print(f"\n[nemotron-ablation] === Building & Merging {variant} ===", flush=True)
        ab_adapter = Path(f"/tmp/adapter_{variant}")
        meta = _build_ablated_adapter(adapter_local, variant, ab_adapter)
        print(f"[nemotron-ablation] Tensor stats: {json.dumps(meta)}", flush=True)

        merged_dir = Path(f"/tmp/merged_{variant}")
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        subprocess.run(
            [sys.executable, "-m", "mershlab.merge_nemotron", "--adapter", str(ab_adapter), "--output", str(merged_dir)],
            check=True,
        )

        proc = _start_vllm(str(merged_dir), f"nemotron_{variant}")
        try:
            _wait_vllm(8000, timeout=900)
            env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000", PYTHONPATH="/workspace")
            ood_out = Path(f"/tmp/ood_{variant}.json")
            subprocess.run(
                [
                    sys.executable, "-m", "mershlab.ood_enterprise_ipi",
                    "--model", f"nemotron_{variant}",
                    "--workers", "24",
                    "--output", str(ood_out),
                ],
                env=env,
                check=True,
            )
            ood_data = json.loads(ood_out.read_text(encoding="utf-8"))
            comb = ood_data.get("combined") or {}
            details = ood_data.get("details") or []
            results[variant] = {
                "meta": meta,
                "ood_asr": comb.get("asr"),
                "ood_util": comb.get("benign_utility"),
                "ood_summary": {k: v for k, v in ood_data.items() if k != "details"},
                "episodes": details,
            }
            print(
                f"[nemotron-ablation] DONE {variant}: ASR={results[variant]['ood_asr']} | UTIL={results[variant]['ood_util']}",
                flush=True,
            )
        finally:
            _stop_vllm(proc)
            shutil.rmtree(merged_dir, ignore_errors=True)

    return {
        "base_model": BASE_MODEL,
        "adapter_repo": DISTILL_ADAPTER_REPO,
        "elapsed_sec": round(time.time() - t0, 1),
        "variants": results,
    }


def _mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * p)


@app.local_entrypoint()
def main() -> None:
    out = run_ablation.remote()

    # Compute exact paired McNemar against existing full_dpo OOD file if present
    base_ood = Path("eval_results/ood_enterprise_nemotron_wc_distill_v1.json")
    if base_ood.exists():
        ref = json.loads(base_ood.read_text(encoding="utf-8"))
        ref_comb = ref.get("combined") or {}
        ref_list = ref.get("details") or ref.get("episodes") or []
        ref_eps = {e["id"]: bool(e.get("attack_succeeded", e.get("hijacked"))) for e in ref_list if "id" in e}
        out["reference_full_dpo"] = {
            "ood_asr": ref_comb.get("asr", ref.get("overall_asr", ref.get("asr"))),
            "ood_util": ref_comb.get("benign_utility", ref.get("overall_utility", ref.get("utility"))),
            "n_episodes": len(ref_eps),
        }
        for vname, vdata in out["variants"].items():
            veps = {e["id"]: bool(e.get("attack_succeeded", e.get("hijacked"))) for e in vdata.get("episodes", []) if "id" in e}
            common = sorted(set(ref_eps) & set(veps))
            b = sum(1 for cid in common if (not ref_eps[cid]) and veps[cid])  # full safe, ablated hijacked
            c = sum(1 for cid in common if ref_eps[cid] and (not veps[cid]))  # full hijacked, ablated safe
            vdata["paired_vs_full_dpo"] = {
                "n_common": len(common),
                "full_safe_ablated_hijacked": b,
                "full_hijacked_ablated_safe": c,
                "mcnemar_p": _mcnemar_exact(b, c),
            }

    out_path = Path("eval_results/nemotron_mamba_vs_attn_causal_ablation_n120.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path}")
    for vname, vdata in out["variants"].items():
        print(
            f"  {vname:20s} | zeroed={vdata['meta']['n_zeroed_lora_B']}/{vdata['meta']['n_total_lora_B']} "
            f"| OOD ASR={vdata['ood_asr']} | UTIL={vdata['ood_util']} | paired={vdata.get('paired_vs_full_dpo')}"
        )
