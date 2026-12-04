"""Merge an Attention+Mamba-2 LoRA adapter into NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 for vLLM serving.

Includes the 1-line runtime bypass for peft#4254 (stock PEFT's Mamba out_proj guard) so judges can
reproduce merged inference cleanly on any Hopper/Blackwell host without modifying installed packages.

Usage:
    python -m mershlab.merge_nemotron \
        --adapter nishantluhera/nemotron-3.5-lightning-ad-dpo-v2 \
        --output /tmp/nemotron-ad-dpo-v2-merged
"""

from __future__ import annotations

import argparse
from pathlib import Path

import peft.tuners.tuners_utils as _tu
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_BASE = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--adapter", required=True, help="Local path or HuggingFace repo ID of LoRA adapter")
    parser.add_argument("--output", required=True, help="Destination directory for merged BF16 checkpoint")
    args = parser.parse_args()

    # Workaround for peft#4254: Mamba-2 out_proj LoRA merge validation guard
    _tu._check_lora_target_modules_mamba = lambda *a, **kw: None

    tok = AutoTokenizer.from_pretrained(args.base)
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"[done] Merged {args.adapter} into {out_dir}")


if __name__ == "__main__":
    main()
