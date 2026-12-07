"""Adaptive memory controls for SFT: memory-budget selective gradient checkpointing and frozen vision-tower offload.

Both preserve exact forward and backward math: selective checkpointing skips recomputing decoder layers that safely fit
in measured free GPU memory, and frozen vision-tower offload moves unused vision modules to CPU on text-only batches
(restoring them on demand if image inputs arrive)."""

from __future__ import annotations

import contextlib
import functools
import logging

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

logger = logging.getLogger(__name__)

# Share of total GPU memory the adaptive checkpointing planner may fill; matches DENSE_BUDGET_FRACTION.
_ADAPTIVE_GC_BUDGET_FRACTION = 0.85
# Extra per-layer safety factor over the measured saved-tensor activation footprint.
_PER_LAYER_SAFETY_FACTOR = 1.12
# Submodule attribute names of vision towers / projectors that are idle on text-only batches.
_VISION_SUBMODULE_NAMES = ("vision_tower", "visual", "multi_modal_projector", "mm_projector")


def _find_frozen_vision_modules(model: nn.Module) -> list[nn.Module]:
    """Plain-tensor, fully-frozen vision submodules on a multimodal composite (empty on text-only or FSDP models)."""
    base = base_transformers_model(model)
    roots = [base, getattr(base, "model", None)]
    found: list[nn.Module] = []
    seen: set[int] = set()
    for root in roots:
        if root is None:
            continue
        for name in _VISION_SUBMODULE_NAMES:
            sub = getattr(root, name, None)
            if not isinstance(sub, nn.Module) or id(sub) in seen:
                continue
            params = list(sub.parameters())
            if not params:
                continue
            if any(p.requires_grad or isinstance(p, DTensor) for p in params):
                continue
            seen.add(id(sub))
            found.append(sub)
    return found


class AdaptiveMemoryController:
    """Per-trainer controller for frozen vision-tower offload and step-1-calibrated selective gradient checkpointing."""

    def __init__(self, model: nn.Module, *, enable_selective_gc: bool) -> None:
        self._model = model
        self._vision_modules = _find_frozen_vision_modules(model)
        self._vision_offloaded = False
        self._vision_device: torch.device | None = None

        self._layers: list[nn.Module] = []
        self._gc_state = "disabled"
        self._planned_tokens = 0
        self._calibration_step = 0
        self._probe_layer_bytes = 0
        self._probe_handle = None
        if enable_selective_gc and torch.cuda.is_available():
            base = base_transformers_model(model)
            backbone = backbone_with_layers(base)
            layers = list(decoder_layers(backbone) or ()) if backbone is not None else []
            if layers and all(isinstance(layer, GradientCheckpointingLayer) for layer in layers):
                self._layers = layers
                self._gc_state = "ready"

    def _release_probe(self) -> None:
        if self._probe_handle is not None:
            probe_layer, checkpoint_fn, early_stop = self._probe_handle
            probe_layer._gradient_checkpointing_func = checkpoint_fn
            with contextlib.suppress(Exception):
                early_stop.__exit__(None, None, None)
            self._probe_handle = None

    def __del__(self) -> None:
        self._release_probe()

    def before_forward(self, inputs: dict, *, training: bool, step: int = 0) -> None:
        """Manage frozen vision offload and selective-GC calibration / length-guard before each micro-step forward."""
        has_images = inputs.get("pixel_values") is not None
        if self._vision_modules:
            if not has_images and not self._vision_offloaded:
                first_param = next(self._vision_modules[0].parameters(), None)
                if first_param is not None and first_param.is_cuda:
                    self._vision_device = first_param.device
                    for sub in self._vision_modules:
                        sub.to("cpu")
                    torch.cuda.empty_cache()
                    self._vision_offloaded = True
            elif has_images and self._vision_offloaded and self._vision_device is not None:
                for sub in self._vision_modules:
                    sub.to(self._vision_device)
                self._vision_offloaded = False

        if not training or not self._layers:
            if not training and self._gc_state == "calibrating":
                self._release_probe()
                self._gc_state = "ready"
            return

        tokens = inputs["input_ids"].numel() if "input_ids" in inputs else 0
        if self._gc_state == "ready":
            self._calibration_step = step
            self._start_calibration(tokens)
        elif self._gc_state == "calibrating":
            if step > self._calibration_step:
                self._finish_calibration(tokens)
            elif tokens > self._planned_tokens:
                self._planned_tokens = tokens
        elif self._gc_state == "applied" and tokens > self._planned_tokens:
            # Longer micro-batch than calibrated: restore full checkpointing to prevent OOM.
            for layer in self._layers:
                layer.gradient_checkpointing = True
            self._gc_state = "disabled"

    def _start_calibration(self, tokens: int) -> None:
        device = next(self._layers[0].parameters()).device
        if device.type != "cuda":
            self._gc_state = "disabled"
            return
        probe_layer = self._layers[-1]
        checkpoint_fn = getattr(probe_layer, "_gradient_checkpointing_func", None)
        if checkpoint_fn is None:
            self._gc_state = "disabled"
            return
        self._planned_tokens = tokens
        self._probe_layer_bytes = 0
        torch.cuda.reset_peak_memory_stats(device)

        def measure_inner(fn, *args, **kwargs):
            if not in_backward_pass():
                return fn(*args, **kwargs)
            before = torch.cuda.memory_allocated(device)
            out = fn(*args, **kwargs)
            delta = torch.cuda.memory_allocated(device) - before
            if delta > self._probe_layer_bytes:
                self._probe_layer_bytes = delta
            return out

        @functools.wraps(checkpoint_fn)
        def measuring(fn, *args, **kwargs):
            return checkpoint_fn(functools.partial(measure_inner, fn), *args, **kwargs)

        probe_layer._gradient_checkpointing_func = measuring
        early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        early_stop.__enter__()
        self._probe_handle = (probe_layer, checkpoint_fn, early_stop)
        self._gc_state = "calibrating"

    def _finish_calibration(self, next_tokens: int) -> None:
        self._release_probe()

        device = next(self._layers[0].parameters()).device
        peak_bytes = torch.cuda.max_memory_allocated(device)
        total_bytes = torch.cuda.get_device_properties(device).total_memory
        budget_bytes = int(total_bytes * _ADAPTIVE_GC_BUDGET_FRACTION)
        headroom = budget_bytes - peak_bytes

        per_layer = self._probe_layer_bytes
        if per_layer <= 0:
            # Conservative fallback if the recompute delta was masked by allocator reuse.
            hidden = getattr(base_transformers_model(self._model).config, "hidden_size", 4096)
            if hasattr(base_transformers_model(self._model).config, "text_config"):
                hidden = getattr(base_transformers_model(self._model).config.text_config, "hidden_size", hidden)
            per_layer = max(1, 24 * self._planned_tokens * hidden * 2)

        safe_per_layer = max(1, int(per_layer * _PER_LAYER_SAFETY_FACTOR))
        uncheckpointed = max(0, min(len(self._layers), headroom // safe_per_layer)) if headroom > 0 else 0
        if next_tokens > self._planned_tokens:
            uncheckpointed = 0

        if dist.is_initialized() and dist.get_world_size() > 1:
            t = torch.tensor(uncheckpointed, device=device, dtype=torch.int64)
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            uncheckpointed = int(t.item())

        if uncheckpointed > 0:
            for layer in self._layers[-uncheckpointed:]:
                layer.gradient_checkpointing = False
            logger.info(
                "Adaptive selective GC: disabled checkpointing on %d/%d layers "
                "(step-1 peak=%.2f GiB, layer_delta=%.2f MiB, budget=%.2f GiB)",
                uncheckpointed,
                len(self._layers),
                peak_bytes / (1024**3),
                per_layer / (1024**2),
                budget_bytes / (1024**3),
            )
            self._gc_state = "applied"
        else:
            self._gc_state = "disabled"
