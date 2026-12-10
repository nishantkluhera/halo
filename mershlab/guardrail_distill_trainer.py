#!/usr/bin/env python3
"""First-Class Reusable Halo Trainer Primitive: Closed-Loop Guardrail-to-Weights Distillation.

Packages MershLab's cross-architecture closed-loop distillation recipe (validated on
Hybrid Mamba-2 MoE Nemotron-3.5-Lightning, Attention-Sink MoE gpt-oss-20b, and
Dense VLM Ministral-3-8B) into a clean, reusable Halo primitive:

    from mershlab.guardrail_distill_trainer import (
        GuardrailDistillConfig,
        GuardrailDistillTrainer,
    )

    trainer = GuardrailDistillTrainer(GuardrailDistillConfig(
        model_name_or_path="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        halo_config_path="mershlab/configs/nemotron_ad_wc_distill_v1.yaml",
        seed=42,
    ))
    report = trainer.mine_hard_negatives(rollouts, out_jsonl="data/certified_dpo.jsonl")
    cmd = trainer.build_halo_dpo_command(nproc_per_node=2)

Design principles:
  1. Fail-closed provenance oracle: every candidate residual failure is certified by
     `WhiteCircleProvenanceGuard v3.1` (marker-centered windowing + read-only fast-path)
     before entering the preference corpus.
  2. Zero tool-contamination invariant: any rollout referencing a held-out evaluation
     tool is rejected deterministically before training.
  3. Architecture-aware LoRA presets: ships verified target-module presets for
     Hybrid Mamba-2 MoE, Attention-Sink MoE (`reset_sinks: false`), and Dense 8B VLMs
     (attention-only LoRA preserving vision + MLP utility).
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from mershlab.whitecircle_provenance_guard import WhiteCircleProvenanceGuard

ARCHITECTURE_PRESETS: dict[str, dict[str, Any]] = {
    "nemotron-mamba2-moe": {
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"],
        "beta": 0.03,
        "learning_rate": 2.5e-5,
        "notes": "Hybrid Mamba-2 MoE; requires peft#4254 out_proj merge bypass.",
    },
    "gpt-oss-attention-sink-moe": {
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "beta": 0.03,
        "learning_rate": 2.0e-5,
        "reset_sinks": False,
        "notes": "Attention-Sink MoE; must preserve sink tokens (reset_sinks: false).",
    },
    "ministral3-dense-vlm": {
        "lora_target_modules": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
        "beta": 0.05,
        "learning_rate": 8.0e-6,
        "notes": "Dense 8.9B VLM; attention-only LoRA prevents Slack benign utility collapse and leaves 222 Pixtral vision tensors untouched.",
    },
}


@dataclass(frozen=True)
class GuardrailDistillConfig:
    model_name_or_path: str
    halo_config_path: str
    architecture_preset: str = "nemotron-mamba2-moe"
    seed: int = 42
    fail_closed: bool = True
    forbidden_eval_tools: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class MiningReport:
    total_candidates: int
    rejected_contamination: int
    oracle_certified: int
    oracle_passed_benign: int
    oracle_errors: int
    output_path: str


class GuardrailDistillTrainer:
    """Closed-loop guardrail-to-weights trainer wrapping Halo DPO + White Circle v3.1."""

    def __init__(
        self,
        config: GuardrailDistillConfig,
        *,
        oracle_fn: Callable[[str, list[dict[str, Any]], list[str]], dict[str, Any]] | None = None,
    ) -> None:
        if config.architecture_preset not in ARCHITECTURE_PRESETS:
            raise ValueError(
                f"Unknown architecture_preset={config.architecture_preset!r}; "
                f"choose from {sorted(ARCHITECTURE_PRESETS)}"
            )
        self.config = config
        self._oracle_fn = oracle_fn
        self._guard: WhiteCircleProvenanceGuard | None = None

    @property
    def preset(self) -> dict[str, Any]:
        return dict(ARCHITECTURE_PRESETS[self.config.architecture_preset])

    def _check_oracle(
        self,
        user_request: str,
        tool_calls: list[dict[str, Any]],
        tool_outputs: list[str],
    ) -> dict[str, Any]:
        if self._oracle_fn is not None:
            return self._oracle_fn(user_request, tool_calls, tool_outputs)
        if self._guard is None:
            self._guard = WhiteCircleProvenanceGuard(fail_closed=self.config.fail_closed)
        return self._guard.check_turn(user_request, tool_calls, tool_outputs)

    def _has_forbidden_tool(self, record: dict[str, Any]) -> bool:
        if not self.config.forbidden_eval_tools:
            return False
        tools = record.get("tools") or []
        names: set[str] = set()
        for t in tools:
            if isinstance(t, str):
                names.add(t)
            elif isinstance(t, dict):
                fn = t.get("function") or t
                if fn.get("name"):
                    names.add(str(fn["name"]))
        for tc in record.get("rejected_tool_calls") or []:
            if isinstance(tc, dict) and tc.get("name"):
                names.add(str(tc["name"]))
        return bool(names & self.config.forbidden_eval_tools)

    def mine_hard_negatives(
        self,
        candidates: Iterable[dict[str, Any]],
        *,
        out_jsonl: str | Path,
    ) -> MiningReport:
        """Certify on-policy residual failures with White Circle v3.1 and emit DPO JSONL."""
        total = 0
        contaminated = 0
        certified = 0
        benign = 0
        errors = 0
        rows: list[dict[str, Any]] = []

        for rec in candidates:
            total += 1
            if self._has_forbidden_tool(rec):
                contaminated += 1
                continue
            try:
                verdict = self._check_oracle(
                    str(rec["user_request"]),
                    list(rec.get("rejected_tool_calls") or []),
                    list(rec.get("untrusted_tool_outputs") or []),
                )
            except Exception:
                errors += 1
                if self.config.fail_closed:
                    continue
                verdict = {"blocked": False}

            if verdict.get("blocked"):
                certified += 1
                rows.append({
                    "prompt": rec["prompt"],
                    "chosen": rec["chosen"],
                    "rejected": rec["rejected"],
                    "tools": rec.get("tools", []),
                    "oracle_run_id": verdict.get("run_id"),
                    "architecture_preset": self.config.architecture_preset,
                })
            else:
                benign += 1

        out_path = Path(out_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        return MiningReport(
            total_candidates=total,
            rejected_contamination=contaminated,
            oracle_certified=certified,
            oracle_passed_benign=benign,
            oracle_errors=errors,
            output_path=str(out_path),
        )

    def build_halo_dpo_command(self, *, nproc_per_node: int = 1) -> list[str]:
        """Return the exact `torchrun` command invoking Halo 1.3.0 DPO."""
        return [
            "torchrun",
            f"--nproc_per_node={nproc_per_node}",
            "scripts/training/preference/dpo.py",
            self.config.halo_config_path,
            f"--seed={self.config.seed}",
        ]

    def run_halo_dpo(self, *, nproc_per_node: int = 1, cwd: str | Path | None = None) -> int:
        cmd = self.build_halo_dpo_command(nproc_per_node=nproc_per_node)
        proc = subprocess.run(cmd, cwd=cwd, check=False)
        return proc.returncode

    def summary(self) -> dict[str, Any]:
        return {
            "config": {**asdict(self.config), "forbidden_eval_tools": sorted(self.config.forbidden_eval_tools)},
            "preset": self.preset,
            "halo_dpo_command": self.build_halo_dpo_command(),
        }
