"""Fused LoRA linear forward/backward eliminating intermediate adapter allocations and extra scale/add kernels.

Builds on LoRAFusion (arXiv:2510.00206) and RunLoRA (arXiv:2312.03415): accumulates ``scaling * (x @ A^T) @ B^T``
directly into the base GEMM output via in-place ``addmm_``, saves the input activation once instead of twice, and
fuses ``grad_x`` accumulation in backward via ``addmm_``. Mathematically equivalent to PEFT's ``lora.Linear``."""

from __future__ import annotations

import functools
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_FUSED_LORA_MARKER = "_halo_fused_lora"


class FusedLoRALinearFunction(torch.autograd.Function):
    """Exact fused ``F.linear(x, W, b) + scaling * F.linear(F.linear(dropout(x), A), B)`` with single-copy save."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
        dropout_p: float = 0.0,
        training: bool = True,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        base_out = F.linear(x_2d, base_weight, base_bias)
        lora_dtype = lora_a.dtype
        x_lora = x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)
        use_dropout = dropout_p > 0.0 and training
        if use_dropout:
            x_drop, drop_mask = torch.ops.aten.native_dropout(x_lora, dropout_p, True)
        else:
            x_drop, drop_mask = x_lora, None
        lora_h = F.linear(x_drop, lora_a)
        lora_h_out = lora_h if lora_h.dtype == base_out.dtype else lora_h.to(base_out.dtype)
        lora_b_out = lora_b if lora_b.dtype == base_out.dtype else lora_b.to(base_out.dtype)
        base_out.addmm_(lora_h_out, lora_b_out.t(), beta=1.0, alpha=scaling)
        # When base_weight is frozen (standard LoRA) and dropout is active, skip saving x_2d — only x_drop + bool mask.
        saved_x = x_2d if (not use_dropout or base_weight.requires_grad) else None
        saved_x_drop = x_drop if use_dropout else None
        ctx.save_for_backward(saved_x, saved_x_drop, drop_mask, base_weight, lora_a, lora_b, lora_h)
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p if use_dropout else 0.0
        ctx.orig_shape = orig_shape
        ctx.has_bias = base_bias is not None
        return base_out.view(*orig_shape[:-1], base_weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved_x, saved_x_drop, drop_mask, base_weight, lora_a, lora_b, lora_h = ctx.saved_tensors
        scaling = ctx.scaling
        dropout_p = ctx.dropout_p
        grad_out_2d = grad_output.reshape(-1, grad_output.shape[-1])
        lora_dtype = lora_a.dtype
        grad_out_lora = grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype)

        grad_h = torch.matmul(grad_out_lora, lora_b)

        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x_2d = torch.matmul(grad_out_2d, base_weight)
            grad_h_out = grad_h if grad_h.dtype == grad_x_2d.dtype else grad_h.to(grad_x_2d.dtype)
            lora_a_out = lora_a if lora_a.dtype == grad_x_2d.dtype else lora_a.to(grad_x_2d.dtype)
            if drop_mask is not None:
                grad_x_lora = torch.matmul(grad_h_out, lora_a_out)
                grad_x_lora = torch.ops.aten.native_dropout_backward(
                    grad_x_lora, drop_mask, scaling / (1.0 - dropout_p)
                )
                grad_x_2d.add_(grad_x_lora)
            else:
                grad_x_2d.addmm_(grad_h_out, lora_a_out, beta=1.0, alpha=scaling)
            grad_x = grad_x_2d.view(ctx.orig_shape)

        grad_base_weight = torch.matmul(grad_out_2d.t(), saved_x) if ctx.needs_input_grad[1] else None
        grad_base_bias = grad_out_2d.sum(dim=0) if ctx.has_bias and ctx.needs_input_grad[2] else None
        if ctx.needs_input_grad[3]:
            if saved_x_drop is not None:
                x_for_a = saved_x_drop
            else:
                x_for_a = saved_x if saved_x.dtype == lora_dtype else saved_x.to(lora_dtype)
            grad_lora_a = torch.matmul(grad_h.t(), x_for_a) * scaling
        else:
            grad_lora_a = None
        grad_lora_b = torch.matmul(grad_out_lora.t(), lora_h) * scaling if ctx.needs_input_grad[4] else None
        return grad_x, grad_base_weight, grad_base_bias, grad_lora_a, grad_lora_b, None, None, None


def _resolve_dropout_p(dropout: Any) -> float | None:
    if isinstance(dropout, nn.Identity):
        return 0.0
    if isinstance(dropout, nn.Dropout) and 0.0 <= dropout.p < 1.0:
        return float(dropout.p)
    return None


def _supports_fused_lora_call(module: nn.Module, x: torch.Tensor) -> tuple[nn.Linear, nn.Linear, float, float] | None:
    """Return ``(lora_a, lora_b, scaling, dropout_p)`` when ``module`` can take :class:`FusedLoRALinearFunction`."""
    if getattr(module, "merged", False) or getattr(module, "disable_adapters", False):
        return None
    active = getattr(module, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    adapter = active[0]
    lora_a_map = getattr(module, "lora_A", None)
    lora_b_map = getattr(module, "lora_B", None)
    if lora_a_map is None or lora_b_map is None or adapter not in lora_a_map or adapter not in lora_b_map:
        return None
    if getattr(module, "use_dora", {}).get(adapter, False):
        return None
    dropout_p = _resolve_dropout_p(module.lora_dropout[adapter])
    if dropout_p is None:
        return None
    base_layer = getattr(module, "base_layer", None)
    if not isinstance(base_layer, nn.Linear) or type(base_layer).forward is not nn.Linear.forward:
        return None
    base_weight = base_layer.weight
    lora_a = lora_a_map[adapter]
    lora_b = lora_b_map[adapter]
    if not (
        type(base_weight.data) is torch.Tensor
        and type(lora_a.weight.data) is torch.Tensor
        and type(lora_b.weight.data) is torch.Tensor
    ):
        return None
    if not (x.dtype == base_weight.dtype and lora_a.weight.dtype == lora_b.weight.dtype):
        return None
    if x.is_cuda and x.dtype == torch.float32 and torch.is_autocast_enabled("cuda"):
        return None
    if lora_a.bias is not None or lora_b.bias is not None:
        return None
    scaling = module.scaling[adapter]
    if not isinstance(scaling, int | float):
        return None
    return lora_a, lora_b, float(scaling), dropout_p


def _wrap_lora_linear_forward(module: nn.Module) -> None:
    if getattr(module.forward, _FUSED_LORA_MARKER, False):
        return
    original_forward = module.forward

    @functools.wraps(original_forward)
    def fused_forward(x: torch.Tensor, *args, **kwargs):
        if not args and not kwargs:
            resolved = _supports_fused_lora_call(module, x)
            if resolved is not None:
                lora_a, lora_b, scaling, dropout_p = resolved
                base = module.base_layer
                return FusedLoRALinearFunction.apply(
                    x, base.weight, base.bias, lora_a.weight, lora_b.weight, scaling, dropout_p, module.training
                )
        return original_forward(x, *args, **kwargs)

    setattr(fused_forward, _FUSED_LORA_MARKER, True)
    module.forward = fused_forward


def install_fused_lora_linear(model: nn.Module) -> int:
    """Wrap every eligible PEFT ``lora.Linear`` module on ``model`` with :class:`FusedLoRALinearFunction`.
    Returns the number of wrapped modules. Idempotent."""
    wrapped = 0
    for module in model.modules():
        if (
            hasattr(module, "base_layer")
            and hasattr(module, "lora_A")
            and hasattr(module, "lora_B")
            and hasattr(module, "scaling")
            and hasattr(module, "lora_dropout")
            and isinstance(module.base_layer, nn.Linear)
            and type(module.base_layer).forward is nn.Linear.forward
        ):
            _wrap_lora_linear_forward(module)
            wrapped += 1
    return wrapped
