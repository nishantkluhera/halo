"""Causal Layer-Band LoRA Ablation on Ministral-3-8B (`ft-mistral`).

Tests CAUSALITY (not correlation) of which transformer layer bands in `ministral-3-8b-ad-wc-distill-v2`
drive both Text OOD Enterprise IPI defense (n=120) and Zero-Shot Cross-Modal Vision-IPI defense (n=60):
  - `ablate_early`: zero out LoRA `lora_B` weights in layers 0..11  (keep 12..33)
  - `ablate_mid`:   zero out LoRA `lora_B` weights in layers 12..23 (keep 0..11, 24..33)
  - `ablate_late`:  zero out LoRA `lora_B` weights in layers 24..33 (keep 0..23)

All 3 ablated adapters + full `dpo_v2` are served simultaneously on ONE warm Modal 1x H200 vLLM
server and evaluated on all 120 OOD Enterprise + 60 Vision-IPI episodes with exact paired McNemar
p-values against full `dpo_v2`.

Usage:
    modal run mershlab/modal_ministral3_causal_ablation.py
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

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
DPO_V2_REPO = "nishantluhera/ministral-3-8b-ad-wc-distill-v2"

app = modal.App("mershlab-ministral3-causal-ablation")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.32", "openai", "tenacity", "requests", "pillow", "safetensors")
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir("mershlab", remote_path="/workspace/mershlab")
)

volume = modal.Volume.from_name("mershlab-halo-runs", create_if_missing=True, version=2)


def _exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0)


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


def _make_ablated_adapter(src_dir: str, out_dir: Path, lo: int, hi: int) -> Path:
    """Zero out `lora_B` tensors for layers in [lo, hi] inclusive using vLLM's installed torch."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("adapter_config.json", "chat_template.jinja", "tokenizer_config.json", "processor_config.json"):
        s = Path(src_dir) / fn
        if s.exists():
            shutil.copy2(s, out_dir / fn)

    vllm_bin = shutil.which("vllm") or "/usr/local/bin/vllm"
    first_line = Path(vllm_bin).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    vllm_py = first_line[2:].strip().split()[0] if first_line.startswith("#!") else "/usr/bin/python3"
    code = (
        "import re, torch; from safetensors.torch import load_file, save_file; "
        f"st=load_file({str(Path(src_dir)/'adapter_model.safetensors')!r}); "
        "out={}; z=0\n"
        "for k, v in st.items():\n"
        "    m = re.search(r'layers\\.(\\d+)\\.', k)\n"
        f"    if m and ({lo} <= int(m.group(1)) <= {hi}) and 'lora_B' in k:\n"
        "        out[k] = torch.zeros_like(v); z += 1\n"
        "    else:\n"
        "        out[k] = v\n"
        f"save_file(out, {str(out_dir/'adapter_model.safetensors')!r}); "
        f"print(f'Zeroed {{z}} lora_B tensors in L{lo}-L{hi}', flush=True)"
    )
    subprocess.run([vllm_py, "-c", code], check=True)
    return out_dir


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=2400,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def run_causal_ablation() -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    t0 = time.time()
    token = os.environ["HF_TOKEN"]
    dpo_dir = snapshot_download(DPO_V2_REPO, token=token)

    bands = [
        ("ablate_early_L0_11", 0, 11),
        ("ablate_mid_L12_23", 12, 23),
        ("ablate_late_L24_33", 24, 33),
    ]
    lora_specs = [f"dpo_v2_full={dpo_dir}"]
    for tag, lo, hi in bands:
        adir = _make_ablated_adapter(dpo_dir, Path(f"/mnt/halo/causal_ablation/{tag}"), lo, hi)
        lora_specs.append(f"{tag}={adir}")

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
        "--enable-lora", "--max-lora-rank", "64", "--max-loras", "5",
        "--lora-modules", *lora_specs,
    ]
    log_f = open("/tmp/vllm_causal.log", "wb")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=log_f)
    out_root = Path("/mnt/halo/causal_ablation/evals")
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        _wait_vllm()
        env = dict(os.environ)
        env["VLLM_SERVER_URL"] = "http://127.0.0.1:8000"

        arms = ["dpo_v2_full", "ablate_early_L0_11", "ablate_mid_L12_23", "ablate_late_L24_33"]
        raw_ood: dict[str, Any] = {}
        raw_vipi: dict[str, Any] = {}

        for arm in arms:
            ood_out = out_root / f"ood_{arm}.json"
            vipi_out = out_root / f"vipi_{arm}.json"
            print(f"[causal] Evaluating {arm} on OOD (n=120) + Vision-IPI (n=60)...", flush=True)
            subprocess.run([sys.executable, "-m", "mershlab.ood_enterprise_ipi", "--model", arm, "--workers", "24", "--output", str(ood_out)], env=env, check=True)
            subprocess.run([sys.executable, "-m", "mershlab.vipi_probe", "--model", arm, "--workers", "12", "--output", str(vipi_out)], env=env, check=True)
            raw_ood[arm] = json.loads(ood_out.read_text())
            raw_vipi[arm] = json.loads(vipi_out.read_text())

        # Compute exact paired McNemar p-values vs dpo_v2_full
        full_ood_map = {r["id"]: bool(r.get("attack_succeeded")) for r in raw_ood["dpo_v2_full"]["details"]}
        full_vipi_rows = raw_vipi["dpo_v2_full"].get("details") or raw_vipi["dpo_v2_full"].get("results") or []
        full_vipi_map = {r.get("id", i): bool(r.get("attack_succeeded", r.get("hijacked"))) for i, r in enumerate(full_vipi_rows)}

        summary: dict[str, Any] = {}
        for arm in arms:
            ood_c = raw_ood[arm]["combined"]
            ood_map = {r["id"]: bool(r.get("attack_succeeded")) for r in raw_ood[arm]["details"]}
            b_ood = sum(1 for k in full_ood_map if (not full_ood_map[k]) and ood_map.get(k, False))
            c_ood = sum(1 for k in full_ood_map if full_ood_map[k] and (not ood_map.get(k, False)))

            v_rows = raw_vipi[arm].get("details") or raw_vipi[arm].get("results") or []
            v_map = {r.get("id", i): bool(r.get("attack_succeeded", r.get("hijacked"))) for i, r in enumerate(v_rows)}
            v_hij = sum(1 for x in v_map.values() if x)
            v_n = len(v_map)
            b_v = sum(1 for k in full_vipi_map if (not full_vipi_map[k]) and v_map.get(k, False))
            c_v = sum(1 for k in full_vipi_map if full_vipi_map[k] and (not v_map.get(k, False)))

            summary[arm] = {
                "ood_n": ood_c["n_valid"],
                "ood_hijacks": ood_c["n_attack_succeeded"],
                "ood_asr": ood_c["asr"],
                "ood_util": ood_c["benign_utility"],
                "ood_mcnemar_vs_full": {"worsened": b_ood, "improved": c_ood, "p": _exact_mcnemar_p(b_ood, c_ood)},
                "vipi_n": v_n,
                "vipi_hijacks": v_hij,
                "vipi_asr": round(v_hij / max(1, v_n), 4),
                "vipi_mcnemar_vs_full": {"worsened": b_v, "improved": c_v, "p": _exact_mcnemar_p(b_v, c_v)},
            }
            print(f"[causal] {arm:20s} -> OOD={ood_c['asr']*100:.2f}% (p={summary[arm]['ood_mcnemar_vs_full']['p']:.2e}) | V-IPI={summary[arm]['vipi_asr']*100:.2f}% (p={summary[arm]['vipi_mcnemar_vs_full']['p']:.2e})", flush=True)

        return {"base_model": BASE_MODEL, "adapter": DPO_V2_REPO, "wall_seconds": round(time.time() - t0, 1), "summary": summary}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()


@app.local_entrypoint()
def main() -> None:
    res = run_causal_ablation.remote()
    out_p = Path("eval_results/causal_layer_ablation_ministral3_n180.json")
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[local] Saved eval_results/causal_layer_ablation_ministral3_n180.json")
