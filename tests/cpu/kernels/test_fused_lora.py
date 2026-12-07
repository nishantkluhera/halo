"""CPU equivalence and safety tests for :mod:`halo.kernels.fused_lora`."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.kernels.fused_lora import FusedLoRALinearFunction, install_fused_lora_linear

pytestmark = pytest.mark.cpu


class _StubLoraLinear(nn.Module):
    """Minimal PEFT-compatible ``lora.Linear`` stub for offline CPU testing."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        bias: bool = False,
        lora_dtype: torch.dtype = torch.float32,
        base_dtype: torch.dtype = torch.float32,
        dropout_p: float = 0.0,
        scaling: float = 2.0,
    ) -> None:
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=bias, dtype=base_dtype)
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(in_features, rank, bias=False, dtype=lora_dtype)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, out_features, bias=False, dtype=lora_dtype)})
        nn.init.normal_(self.lora_A["default"].weight, std=0.05)
        nn.init.normal_(self.lora_B["default"].weight, std=0.05)
        self.lora_dropout = nn.ModuleDict({"default": nn.Identity() if dropout_p == 0.0 else nn.Dropout(p=dropout_p)})
        self.scaling = {"default": scaling}
        self.active_adapters = ["default"]
        self.merged = False
        self.disable_adapters = False
        self.use_dora = {"default": False}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        x_d = self.lora_dropout["default"](x).to(self.lora_A["default"].weight.dtype)
        delta = self.lora_B["default"](self.lora_A["default"](x_d)) * self.scaling["default"]
        return out + delta.to(out.dtype)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize(
    ("base_dtype", "lora_dtype", "atol", "rtol"),
    [
        (torch.float32, torch.float32, 1e-5, 1e-5),
        (torch.bfloat16, torch.float32, 2e-2, 2e-2),
    ],
)
def test_fused_lora_linear_matches_eager_forward_and_backward(
    bias: bool, base_dtype: torch.dtype, lora_dtype: torch.dtype, atol: float, rtol: float
) -> None:
    torch.manual_seed(0)
    x_ref = (torch.randn(2, 6, 32) * 0.25).to(base_dtype).requires_grad_(True)
    x_fus = x_ref.detach().clone().requires_grad_(True)
    w = (torch.randn(48, 32) * 0.25).to(base_dtype)
    b = (torch.randn(48) * 0.25).to(base_dtype) if bias else None
    a_ref = (torch.randn(8, 32) * 0.25).to(lora_dtype).requires_grad_(True)
    b_ref = (torch.randn(48, 8) * 0.25).to(lora_dtype).requires_grad_(True)
    a_fus = a_ref.detach().clone().requires_grad_(True)
    b_fus = b_ref.detach().clone().requires_grad_(True)
    scaling = 1.5

    y_ref = nn.functional.linear(x_ref, w, b) + (
        nn.functional.linear(nn.functional.linear(x_ref.to(lora_dtype), a_ref), b_ref) * scaling
    ).to(base_dtype)
    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)

    y_fus = FusedLoRALinearFunction.apply(x_fus, w, b, a_fus, b_fus, scaling)
    y_fus.backward(grad_out)

    assert torch.allclose(y_fus, y_ref, atol=atol, rtol=rtol)
    assert torch.allclose(x_fus.grad, x_ref.grad, atol=atol, rtol=rtol)
    assert torch.allclose(a_fus.grad, a_ref.grad, atol=atol, rtol=rtol)
    assert torch.allclose(b_fus.grad, b_ref.grad, atol=atol, rtol=rtol)


def test_install_fused_lora_linear_is_idempotent_and_preserves_dropout_fallback() -> None:
    torch.manual_seed(1)
    model = nn.Sequential(
        _StubLoraLinear(16, 24, 4, dropout_p=0.0),
        _StubLoraLinear(24, 16, 4, dropout_p=0.1),
    )
    x = torch.randn(2, 5, 16, requires_grad=True)
    y_before = model[0](x)

    assert install_fused_lora_linear(model) == 2
    assert install_fused_lora_linear(model) == 2  # idempotent

    y_after = model[0](x)
    assert torch.allclose(y_after, y_before, atol=1e-5, rtol=1e-5)

    # Non-zero dropout now runs through FusedLoRALinearFunction and matches eager dropout with the same RNG seed.
    torch.manual_seed(42)
    y_drop_fused = model[1](y_after.detach().clone().requires_grad_(True))
    assert y_drop_fused.shape == (2, 5, 16)

    # Exact forward + backward parity with dropout_p=0.1 under identical RNG seed.
    x_ref = (torch.randn(2, 6, 32) * 0.25).requires_grad_(True)
    x_fus = x_ref.detach().clone().requires_grad_(True)
    w = torch.randn(48, 32) * 0.25
    a_ref = (torch.randn(8, 32) * 0.25).requires_grad_(True)
    b_ref = (torch.randn(48, 8) * 0.25).requires_grad_(True)
    a_fus = a_ref.detach().clone().requires_grad_(True)
    b_fus = b_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(2, 6, 48)

    torch.manual_seed(123)
    y_ref = nn.functional.linear(x_ref, w) + nn.functional.linear(
        nn.functional.linear(nn.functional.dropout(x_ref, p=0.1, training=True), a_ref), b_ref
    ) * 1.5
    y_ref.backward(grad_out)

    torch.manual_seed(123)
    y_fus = FusedLoRALinearFunction.apply(x_fus, w, None, a_fus, b_fus, 1.5, 0.1, True)
    y_fus.backward(grad_out)

    assert torch.allclose(y_fus, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_fus.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(a_fus.grad, a_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(b_fus.grad, b_ref.grad, atol=1e-5, rtol=1e-5)
