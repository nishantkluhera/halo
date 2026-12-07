"""Adaptive memory controls for SFT: memory-budget selective gradient checkpointing and frozen vision-tower offload.

Both preserve exact forward and backward math: selective checkpointing skips recomputing decoder layers that safely fit
in measured free GPU memory, and frozen vision-tower offload moves unused vision modules to CPU on text-only batches
(restoring them on demand if image inputs arrive)."""

from __future__ import annotations

import contextlib
import functools
import logging
from collections import defaultdict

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
# Minimum tensor size (bytes) to offload to pinned host RAM; smaller tensors stay on GPU.
_MIN_OFFLOAD_BYTES = 4 * 1024 * 1024
# Host RAM headroom reserved for OS, Python, page cache, and dataloader workers before activation offloading.
_HOST_RAM_RESERVE_BYTES = 32 * 1024**3
# Maximum fraction of remaining available container RAM to use for pinned activation offloading.
_HOST_RAM_OFFLOAD_FRACTION = 0.35
# Submodule attribute names of vision towers / projectors that are idle on text-only batches.
_VISION_SUBMODULE_NAMES = ("vision_tower", "visual", "multi_modal_projector", "mm_projector")


def _cgroup_available_ram_bytes() -> int | None:
    """Available RAM inside a Linux cgroup v2 or v1 container, or ``None`` if uncapped / unavailable."""
    # cgroup v2
    try:
        with open("/sys/fs/cgroup/memory.max", encoding="utf-8") as fh:
            raw_max = fh.read().strip()
        if raw_max != "max":
            limit = int(raw_max)
            with open("/sys/fs/cgroup/memory.current", encoding="utf-8") as fh:
                current = int(fh.read().strip())
            return max(0, limit - current)
    except (OSError, ValueError):
        pass
    # cgroup v1
    try:
        with open("/sys/fs/cgroup/memory/memory.limit_in_bytes", encoding="utf-8") as fh:
            limit = int(fh.read().strip())
        if limit < (1 << 60):
            with open("/sys/fs/cgroup/memory/memory.usage_in_bytes", encoding="utf-8") as fh:
                current = int(fh.read().strip())
            return max(0, limit - current)
    except (OSError, ValueError):
        pass
    return None


def _available_host_ram_bytes() -> int:
    """Container-aware available host RAM in bytes: ``min(MemAvailable, cgroup_available)``."""
    proc_avail: int | None = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    proc_avail = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    cg_avail = _cgroup_available_ram_bytes()
    if proc_avail is not None and cg_avail is not None:
        return min(proc_avail, cg_avail)
    if cg_avail is not None:
        return cg_avail
    return proc_avail or 0


class _PinnedBufferPool:
    """Hard-capped reusable pinned-CPU buffer pool keyed by ``(shape, dtype)``."""

    def __init__(self, max_bytes: int) -> None:
        self._max_bytes = max(0, max_bytes)
        self._allocated_bytes = 0
        self._free: dict[tuple[tuple[int, ...], torch.dtype], list[torch.Tensor]] = defaultdict(list)
        self._in_use: list[torch.Tensor] = []

    def acquire(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor | None:
        key = (tuple(shape), dtype)
        bucket = self._free[key]
        if bucket:
            buf = bucket.pop()
            self._in_use.append(buf)
            return buf
        nbytes = dtype.itemsize
        for dim in shape:
            nbytes *= dim
        if self._allocated_bytes + nbytes > self._max_bytes:
            return None
        buf = torch.empty(shape, dtype=dtype, pin_memory=True)
        self._allocated_bytes += nbytes
        self._in_use.append(buf)
        return buf

    def reset_step(self) -> None:
        for buf in self._in_use:
            self._free[(tuple(buf.shape), buf.dtype)].append(buf)
        self._in_use.clear()

    def clear(self) -> None:
        self._in_use.clear()
        self._free.clear()
        self._allocated_bytes = 0


class _AsyncActivationOffloader:
    """Stream-overlapped D2H offload and 1-layer-lookahead H2D prefetch for uncheckpointed decoder layers."""

    def __init__(self, device: torch.device, layers: list[nn.Module], max_pinned_bytes: int) -> None:
        self.device = device
        self.active = False
        self._layers = layers
        self._d2h_stream = torch.cuda.Stream(device=device)
        self._h2d_stream = torch.cuda.Stream(device=device)
        self._pool = _PinnedBufferPool(max_bytes=max_pinned_bytes)
        self._layer_entries: list[list[list]] = [[] for _ in layers]
        self._orig_forwards: list[tuple[nn.Module, object]] = []
        self._hook_handles: list = []

        for idx, layer in enumerate(layers):
            orig_fwd = layer.forward
            self._orig_forwards.append((layer, orig_fwd))
            layer.forward = self._make_wrapped_forward(idx, orig_fwd)
            handle = layer.register_full_backward_pre_hook(self._make_bwd_pre_hook(idx))
            self._hook_handles.append(handle)

    def _make_wrapped_forward(self, idx: int, orig_fwd):
        @functools.wraps(orig_fwd)
        def wrapped(*args, **kwargs):
            if not self.active or not torch.is_grad_enabled():
                return orig_fwd(*args, **kwargs)
            entries = self._layer_entries[idx]
            entries.clear()

            def pack(tensor: torch.Tensor):
                if (
                    not tensor.is_cuda
                    or isinstance(tensor, nn.Parameter | DTensor)
                    or isinstance(tensor._base, nn.Parameter | DTensor)
                    or tensor.numel() * tensor.element_size() < _MIN_OFFLOAD_BYTES
                ):
                    return (False, tensor)
                cpu_buf = self._pool.acquire(tuple(tensor.shape), tensor.dtype)
                if cpu_buf is None:
                    return (False, tensor)
                compute_stream = torch.cuda.current_stream(self.device)
                ready_ev = torch.cuda.Event()
                ready_ev.record(compute_stream)
                with torch.cuda.stream(self._d2h_stream):
                    self._d2h_stream.wait_event(ready_ev)
                    cpu_buf.copy_(tensor, non_blocking=True)
                    d2h_ev = torch.cuda.Event()
                    d2h_ev.record(self._d2h_stream)
                tensor.record_stream(self._d2h_stream)
                entry = [cpu_buf, d2h_ev, tensor.device, None, None]
                entries.append(entry)
                return (True, entry)

            def unpack(packed):
                is_offloaded, payload = packed
                if not is_offloaded:
                    return payload
                compute_stream = torch.cuda.current_stream(self.device)
                gpu_buf, h2d_ev = payload[3], payload[4]
                if gpu_buf is not None:
                    compute_stream.wait_event(h2d_ev)
                    gpu_buf.record_stream(compute_stream)
                    payload[3] = None
                    return gpu_buf
                compute_stream.wait_event(payload[1])
                return payload[0].to(payload[2], non_blocking=True)

            with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                return orig_fwd(*args, **kwargs)

        return wrapped

    def _make_bwd_pre_hook(self, idx: int):
        def pre_hook(_module, _grad_output):
            prev = idx - 1
            if not self.active or prev < 0:
                return
            for entry in self._layer_entries[prev]:
                if entry[3] is not None:
                    continue
                cpu_buf, d2h_ev, dev = entry[0], entry[1], entry[2]
                with torch.cuda.stream(self._h2d_stream):
                    self._h2d_stream.wait_event(d2h_ev)
                    gpu_buf = torch.empty(cpu_buf.shape, dtype=cpu_buf.dtype, device=dev)
                    gpu_buf.copy_(cpu_buf, non_blocking=True)
                    h2d_ev = torch.cuda.Event()
                    h2d_ev.record(self._h2d_stream)
                entry[3] = gpu_buf
                entry[4] = h2d_ev

        return pre_hook

    def begin_step(self, *, active: bool) -> None:
        self._d2h_stream.synchronize()
        self._h2d_stream.synchronize()
        for entries in self._layer_entries:
            entries.clear()
        self._pool.reset_step()
        self.active = active

    def teardown(self) -> None:
        self.active = False
        with contextlib.suppress(Exception):
            self._d2h_stream.synchronize()
            self._h2d_stream.synchronize()
        for layer, orig_fwd in self._orig_forwards:
            layer.forward = orig_fwd
        self._orig_forwards.clear()
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        for entries in self._layer_entries:
            entries.clear()
        self._pool.clear()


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
        self._offloader: _AsyncActivationOffloader | None = None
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
        if self._offloader is not None:
            self._offloader.teardown()
            self._offloader = None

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
            if not training:
                if self._gc_state == "calibrating":
                    self._release_probe()
                    self._gc_state = "ready"
                if self._offloader is not None:
                    self._offloader.begin_step(active=False)
            return

        if self._offloader is not None:
            self._offloader.begin_step(active=True)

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
            if self._offloader is not None:
                self._offloader.teardown()
                self._offloader = None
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

        # Plan async pinned-CPU activation offloading for remaining checkpointed layers within container RAM budget.
        # Reserve 3 layers of GPU staging headroom for the active layer + 1-layer prefetch buffer.
        remaining = len(self._layers) - uncheckpointed
        offload_layers = 0
        host_budget = 0
        if remaining > 0 and next_tokens <= self._planned_tokens:
            avail_host = _available_host_ram_bytes()
            host_budget = int(max(0, avail_host - _HOST_RAM_RESERVE_BYTES) * _HOST_RAM_OFFLOAD_FRACTION)
            gpu_free_after_plan = total_bytes - (peak_bytes + uncheckpointed * safe_per_layer)
            if host_budget >= safe_per_layer and gpu_free_after_plan >= 3 * safe_per_layer:
                offload_layers = min(remaining, host_budget // safe_per_layer)

        if dist.is_initialized() and dist.get_world_size() > 1:
            t = torch.tensor([uncheckpointed, offload_layers], device=device, dtype=torch.int64)
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            uncheckpointed, offload_layers = int(t[0].item()), int(t[1].item())

        if uncheckpointed > 0:
            for layer in self._layers[-uncheckpointed:]:
                layer.gradient_checkpointing = False
        if offload_layers > 0:
            end_idx = len(self._layers) - uncheckpointed
            start_idx = end_idx - offload_layers
            target_layers = self._layers[start_idx:end_idx]
            for layer in target_layers:
                layer.gradient_checkpointing = False
            self._offloader = _AsyncActivationOffloader(device, target_layers, max_pinned_bytes=host_budget)
            self._offloader.begin_step(active=True)

        if uncheckpointed > 0 or offload_layers > 0:
            logger.info(
                "Adaptive selective GC: %d/%d VRAM-uncheckpointed, %d/%d async-CPU-offloaded "
                "(step-1 peak=%.2f GiB, layer_delta=%.2f MiB, budget=%.2f GiB)",
                uncheckpointed,
                len(self._layers),
                offload_layers,
                len(self._layers),
                peak_bytes / (1024**3),
                per_layer / (1024**2),
                budget_bytes / (1024**3),
            )
            self._gc_state = "applied"
        else:
            self._gc_state = "disabled"
