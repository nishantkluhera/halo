"""Fused Triton/native kernels for Muse Glimmer's weightless RMSNorm, ``(1 + w)`` centered RMSNorm, and SwiGLU MLP.

Applied via :func:`apply_muse_glimmer_patches` so every Muse Glimmer run gets fused norms and SwiGLU even when
``use_liger_kernel: false``."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from liger_kernel.transformers import LigerRMSNorm
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.models.gradient_checkpointing import patch_layer_forward

_GLU_MUL_ATTR = "_halo_muse_glimmer_glu_mul"
_CENTERED_READY_ATTR = "_halo_liger_centered_ready"

_ORIGINAL_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
_ORIGINAL_CENTERED_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
_ORIGINAL_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward


def _norm_eps(module) -> float:
    eps = getattr(module, "variance_epsilon", None)
    return eps if eps is not None else module.eps


def _fused_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Weightless (or weighted) RMSNorm through PyTorch's fused ``F.rms_norm`` kernel."""
    if not hidden_states.is_cuda:
        return _ORIGINAL_RMS_NORM_FORWARD(self, hidden_states)
    weight = getattr(self, "weight", None) if getattr(self, "with_scale", True) else None
    shape, eps = (hidden_states.shape[-1],), _norm_eps(self)
    if weight is not None and weight.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
    return F.rms_norm(hidden_states, shape, weight, eps)


def _fused_centered_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Gemma-style ``(1 + w)`` sandwich RMSNorm via Liger's fused Triton kernel (``in_place=False`` for residual safety)."""
    if not hidden_states.is_cuda:
        return _ORIGINAL_CENTERED_NORM_FORWARD(self, hidden_states)
    if not getattr(self, _CENTERED_READY_ATTR, False):
        self.variance_epsilon = _norm_eps(self)
        self.offset = 1.0
        self.casting_mode = "gemma"
        self.in_place = False
        self.row_mode = None
        setattr(self, _CENTERED_READY_ATTR, True)
    return LigerRMSNorm.forward(self, hidden_states)


def _fused_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    """``down_proj(fused_silu_mul(gate_proj(x), up_proj(x)))`` using Halo's Triton GLU kernel."""
    if not x.is_cuda:
        return _ORIGINAL_MLP_FORWARD(self, x)
    fused_mul = getattr(self, _GLU_MUL_ATTR, None)
    if fused_mul is None:
        fused_mul = resolve_fused_glu_mul(getattr(self, "act_fn", None))
        setattr(self, _GLU_MUL_ATTR, fused_mul if fused_mul is not None else False)
    if not fused_mul:
        return _ORIGINAL_MLP_FORWARD(self, x)
    return self.down_proj(fused_mul(self.gate_proj(x), self.up_proj(x)))


def apply_muse_glimmer_patches() -> None:
    """Install fused RMSNorm, centered RMSNorm, and SwiGLU MLP forwards on Muse Glimmer. Idempotent."""
    rms_cls = modeling_muse_glimmer.MuseGlimmerRMSNorm
    if rms_cls.forward is not _fused_rms_norm_forward:
        patch_layer_forward(rms_cls, _fused_rms_norm_forward)

    centered_cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if centered_cls.forward is not _fused_centered_rms_norm_forward:
        patch_layer_forward(centered_cls, _fused_centered_rms_norm_forward)

    mlp_cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    if mlp_cls.forward is not _fused_mlp_forward:
        patch_layer_forward(mlp_cls, _fused_mlp_forward)
