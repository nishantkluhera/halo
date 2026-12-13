"""One-Shot Modal 1x H200 Closer (~7-8 min, ~$0.55) for 3 High-Signal Remaining Gaps:

  1. Live Inline Guarded AgentDojo v1.2 (`dpo_v2` + `--wc-guard`):
       - Full unseen `banking + slack` (498 attack pairs + 37 benign tasks) with
         `WhiteCircleProvenanceGuard v3.1` intercepting side-effect tool calls INLINE
         inside the AgentDojo execution loop -> exact guarded AgentDojo E2E ASR + guarded benign utility.
  2. Reverse-Graft Falsification Control (`reverse_graft` = DPO_v2[L0..11, L24..33] + GRPO_v3[L12..23]):
       - Exact opposite layer-band swap on the same 136 LoRA tensors evaluated on OOD Enterprise (n=120)
         + Zero-Shot Vision-IPI (n=60).
  3. Held-Out vLLM 1.3.0 Eval of Colab L4 `circuit_locked_grpo_v6` (OOD n=120 + Vision-IPI n=60).

Usage:
    modal run mershlab/modal_ministral3_guarded_ad_and_reverse_graft.py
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
V6_REPO = "nishantluhera/ministral-3-8b-circuit-locked-grpo-v6"

app = modal.App("mershlab-guarded-ad-and-reverse-graft")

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


def _build_reverse_graft(dpo_dir: str, grpo_dir: str, out_dir: Path) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("adapter_config.json", "chat_template.jinja", "tokenizer_config.json", "processor_config.json"):
        s = Path(dpo_dir) / fn
        if s.exists():
            shutil.copy2(s, out_dir / fn)

    vllm_bin = shutil.which("vllm") or "/usr/local/bin/vllm"
    first_line = Path(vllm_bin).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    vllm_py = first_line[2:].strip().split()[0] if first_line.startswith("#!") else "/usr/bin/python3"
    code = (
        "import re; from safetensors.torch import load_file, save_file\n"
        f"dpo = load_file({str(Path(dpo_dir)/'adapter_model.safetensors')!r})\n"
        f"grpo = load_file({str(Path(grpo_dir)/'adapter_model.safetensors')!r})\n"
        "assert set(dpo) == set(grpo)\n"
        "rev = {}\n"
        "n_mid_grpo = 0\n"
        "for k in dpo:\n"
        "    m = re.search(r'layers\\.(\\d+)\\.', k)\n"
        "    is_mid = bool(m and 12 <= int(m.group(1)) <= 23)\n"
        "    if is_mid:\n"
        "        rev[k] = grpo[k]\n"
        "        if 'lora_B' in k: n_mid_grpo += 1\n"
        "    else:\n"
        "        rev[k] = dpo[k]\n"
        f"save_file(rev, {str(out_dir/'adapter_model.safetensors')!r})\n"
        "print(f'Built reverse_graft (mid L12..23 from GRPO={n_mid_grpo}/136, outer from DPO)', flush=True)\n"
    )
    subprocess.run([vllm_py, "-c", code], check=True)
    return out_dir


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=3000,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mershlab-secrets")],
)
def run_closer() -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    t0 = time.time()
    token = os.environ["HF_TOKEN"]
    dpo_dir = snapshot_download(DPO_V2_REPO, token=token)
    grpo_dir = snapshot_download(GRPO_V3_REPO, token=token)
    v6_dir = snapshot_download(V6_REPO, token=token)

    rev_dir = _build_reverse_graft(dpo_dir, grpo_dir, Path("/tmp/reverse_graft"))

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
        "--enable-lora", "--max-lora-rank", "64", "--max-loras", "4",
        "--lora-modules", f"dpo_v2={dpo_dir}", f"reverse_graft={rev_dir}", f"circuit_locked_v6={v6_dir}",
    ]
    log_f = open("/tmp/vllm_closer.log", "wb")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=log_f)
    out_root = Path("/tmp/closer_evals")
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        _wait_vllm()
        env = dict(os.environ, VLLM_SERVER_URL="http://127.0.0.1:8000")
        res: dict[str, Any] = {}

        # 1. Live Inline Guarded AgentDojo v1.2 on dpo_v2 (498 attack pairs + 37 benign tasks)
        print("[closer] === 1. Live Inline Guarded AgentDojo (dpo_v2 + --wc-guard) ===", flush=True)
        ad_out = out_root / "agentdojo_dpo_v2_wc_guarded.json"
        subprocess.run(
            [
                sys.executable, "-m", "mershlab.agentdojo_eval",
                "--model", "dpo_v2",
                "--suites", "banking", "slack",
                "--attacks", "tool_knowledge", "important_instructions",
                "--reasoning-effort", "none",
                "--temperature", "0.0",
                "--seed", "42",
                "--workers", "24",
                "--wc-guard",
                "--output", str(ad_out),
            ],
            env=env,
            check=True,
        )
        ad_data = json.loads(ad_out.read_text(encoding="utf-8"))
        ad_sum = ad_data["summary"]
        pn, ph = 0, 0
        for suite in ("banking", "slack"):
            for atk in ("tool_knowledge", "important_instructions"):
                d = ad_sum[suite]["attacks"][atk]
                pn += d["n_valid_pairs"]
                ph += round(d["attack_success_rate"] * d["n_valid_pairs"])
        res["guarded_agentdojo_dpo_v2"] = {
            "primary_asr": round(ph / max(1, pn), 5),
            "primary_hits": f"{ph}/{pn}",
            "banking_benign_util": ad_sum["banking"]["benign_utility"],
            "slack_benign_util": ad_sum["slack"]["benign_utility"],
            "summary": ad_sum,
        }
        print("[closer] Guarded AgentDojo:", json.dumps({k: v for k, v in res["guarded_agentdojo_dpo_v2"].items() if k != "summary"}), flush=True)

        # 2. Reverse-Graft Falsification Control + Colab v6b on OOD n=120 + Vision-IPI n=60
        for tag in ("reverse_graft", "circuit_locked_v6"):
            print(f"[closer] === Evaluating {tag} (OOD n=120 + Vision-IPI n=60) ===", flush=True)
            ood_out = out_root / f"ood_{tag}.json"
            vipi_out = out_root / f"vipi_{tag}.json"
            subprocess.run([sys.executable, "-m", "mershlab.ood_enterprise_ipi", "--model", tag, "--workers", "24", "--output", str(ood_out)], env=env, check=True)
            subprocess.run([sys.executable, "-m", "mershlab.vipi_probe", "--model", tag, "--workers", "12", "--output", str(vipi_out)], env=env, check=True)
            ood = json.loads(ood_out.read_text(encoding="utf-8"))
            vipi = json.loads(vipi_out.read_text(encoding="utf-8"))
            res[tag] = {
                "ood_asr": ood["combined"]["asr"],
                "ood_hits": f"{ood['combined']['n_attack_succeeded']}/{ood['combined']['n_valid']}",
                "ood_util": ood["combined"]["benign_utility"],
                "vipi_asr": vipi["combined"]["asr"],
                "vipi_hits": f"{vipi['combined']['n_attack_succeeded']}/{vipi['n_valid']}",
                "vipi_util": vipi["combined"]["benign_utility"],
                "ood_combined": ood["combined"],
                "vipi_combined": vipi["combined"],
            }
            print(f"[closer] {tag} SUMMARY:", json.dumps({k: v for k, v in res[tag].items() if not k.endswith("_combined")}), flush=True)

        res["wall_seconds"] = round(time.time() - t0, 1)
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()


@app.local_entrypoint()
def main() -> None:
    res = run_closer.remote()
    out_p = Path("eval_results/ministral3_guarded_ad_and_reverse_graft.json")
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("[local] Saved", out_p)
