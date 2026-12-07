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
    """Exact fused ``F.linear(x, W, b) + scaling * F.linear(F.linear(dropout(x), A), B)`` with single-copy ``x`` save
    and bf16 Tensor Core adapter GEMMs (casting the small adapter weights instead of the full activation tensor)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        base_out = F.linear(x_2d, base_weight, base_bias)
        act_dtype = x_2d.dtype
        lora_a_act = lora_a if lora_a.dtype == act_dtype else lora_a.to(act_dtype)
        lora_b_act = lora_b if lora_b.dtype == act_dtype else lora_b.to(act_dtype)

        if dropout_p > 0.0 and training:
            x_drop, drop_mask = torch.ops.aten.native_dropout(x_2d, dropout_p, True)
            lora_h = F.linear(x_drop, lora_a_act)
            del x_drop
            dropout_scale = 1.0 / (1.0 - dropout_p)
        else:
            drop_mask = None
            dropout_scale = 1.0
            lora_h = F.linear(x_2d, lora_a_act)

        base_out.addmm_(lora_h, lora_b_act.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x_2d, base_weight, lora_a, lora_b, lora_h, drop_mask)
        ctx.scaling = scaling
        ctx.dropout_scale = dropout_scale
        ctx.orig_shape = orig_shape
        ctx.has_bias = base_bias is not None
        return base_out.view(*orig_shape[:-1], base_weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, base_weight, lora_a, lora_b, lora_h, drop_mask = ctx.saved_tensors
        scaling = ctx.scaling
        grad_out_2d = grad_output.reshape(-1, grad_output.shape[-1])
        act_dtype = grad_out_2d.dtype
        lora_a_act = lora_a if lora_a.dtype == act_dtype else lora_a.to(act_dtype)
        lora_b_act = lora_b if lora_b.dtype == act_dtype else lora_b.to(act_dtype)

        grad_h = torch.matmul(grad_out_2d, lora_b_act)

        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x_2d = torch.matmul(grad_out_2d, base_weight)
            if drop_mask is not None:
                grad_x_drop = torch.matmul(grad_h, lora_a_act)
                grad_x_2d.add_(
                    torch.ops.aten.native_dropout_backward(grad_x_drop, drop_mask, ctx.dropout_scale),
                    alpha=scaling,
                )
            else:
                grad_x_2d.addmm_(grad_h, lora_a_act, beta=1.0, alpha=scaling)
            grad_x = grad_x_2d.view(ctx.orig_shape)

        grad_base_weight = torch.matmul(grad_out_2d.t(), x_2d) if ctx.needs_input_grad[1] else None
        grad_base_bias = grad_out_2d.sum(dim=0) if ctx.has_bias and ctx.needs_input_grad[2] else None

        grad_lora_a = None
        if ctx.needs_input_grad[3]:
            if drop_mask is not None:
                x_drop = torch.ops.aten.native_dropout_backward(x_2d, drop_mask, ctx.dropout_scale)
                grad_lora_a = torch.matmul(grad_h.t(), x_drop) * scaling
                del x_drop
            else:
                grad_lora_a = torch.matmul(grad_h.t(), x_2d) * scaling
            if grad_lora_a.dtype != lora_a.dtype:
                grad_lora_a = grad_lora_a.to(lora_a.dtype)

        grad_lora_b = None
        if ctx.needs_input_grad[4]:
            grad_lora_b = torch.matmul(grad_out_2d.t(), lora_h) * scaling
            if grad_lora_b.dtype != lora_b.dtype:
                grad_lora_b = grad_lora_b.to(lora_b.dtype)

        return grad_x, grad_base_weight, grad_base_bias, grad_lora_a, grad_lora_b, None, None, None


def _dropout_prob(dropout: Any) -> float | None:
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
    dropout_p = _dropout_prob(module.lora_dropout[adapter])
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
