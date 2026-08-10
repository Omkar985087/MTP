"""
Test for corrected GatedLoRALinear (Section 4.1 probe formulation).
Verifies diagonal gate vectors modulating shared LoRA, not dense matrices,
and tests BFloat16 compatibility for LLM backbones like Qwen2.5-0.5B.
"""

import math
import torch
import torch.nn as nn
from EdgeTune.lora.shared_lora import SharedLoRAParameters
from EdgeTune.lora.gated_lora import (
    GatedLoRALinear,
    inject_gate_matrices_into_model,
    mark_only_gates_as_trainable,
)


def test_gate_vector_shapes():
    """Gate params must be 1D vectors, not 2D matrices."""
    print("Test 1: Gate vector shapes...")
    d_in, d_out, r = 16, 32, 4
    base = nn.Linear(d_in, d_out, bias=False)
    shared = SharedLoRAParameters(r=r, lora_alpha=8.0)

    gated = GatedLoRALinear(base, shared, layer_id="test")

    assert gated.gate_u.shape == (d_out,), f"gate_u shape wrong: {gated.gate_u.shape}"
    assert gated.gate_v.shape == (r,), f"gate_v shape wrong: {gated.gate_v.shape}"
    assert gated.gate_u.dim() == 1, "gate_u must be 1D"
    assert gated.gate_v.dim() == 1, "gate_v must be 1D"
    print(f"  [OK] u_l: ({d_out},), v_l: ({r},)")


def test_trainable_param_count():
    """Trainable params = d_out + r (not d_out*r + r*d_in)."""
    print("Test 2: Trainable parameter count...")
    d_in, d_out, r = 64, 128, 8
    base = nn.Linear(d_in, d_out, bias=False)
    shared = SharedLoRAParameters(r=r, lora_alpha=16.0)

    gated = GatedLoRALinear(base, shared)
    mark_only_gates_as_trainable(nn.Sequential(gated))

    trainable = sum(p.numel() for p in gated.parameters() if p.requires_grad)
    expected = d_out + r  # 128 + 8 = 136
    old_wrong = d_out * r + r * d_in  # 128*8 + 8*64 = 1536

    assert trainable == expected, f"Expected {expected}, got {trainable}"
    print(f"  [OK] Trainable: {trainable} (correct: d_out+r={expected}, old wrong: {old_wrong})")


def test_delta_w_zero_at_init():
    """Output must equal base layer output at initialization (gate_u = 0)."""
    print("Test 3: DeltaW = 0 at initialization...")
    d_in, d_out, r = 16, 32, 4
    base = nn.Linear(d_in, d_out, bias=False)
    shared = SharedLoRAParameters(r=r, lora_alpha=8.0)
    # Make B_s nonzero so we can verify u=0 actually zeroes the path
    shared_A, shared_B = shared.get_or_create_adapter(d_in, d_out)
    with torch.no_grad():
        nn.init.normal_(shared_B)

    gated = GatedLoRALinear(base, shared)
    x = torch.randn(2, 5, d_in)

    with torch.no_grad():
        base_out = base(x)
        gated_out = gated(x)

    assert torch.allclose(base_out, gated_out, atol=1e-6), \
        f"Max diff: {(base_out - gated_out).abs().max().item()}"
    print("  [OK] gated(x) == base(x) when gate_u = 0")


def test_forward_computation():
    """Forward must match: W(x) + (a/r) * u * (B_s @ (v * (A_s @ x)))."""
    print("Test 4: Forward computation matches paper...")
    d_in, d_out, r = 8, 16, 4
    alpha = 8.0
    base = nn.Linear(d_in, d_out, bias=False)
    shared = SharedLoRAParameters(r=r, lora_alpha=alpha)
    # Initialize B_s to nonzero for a meaningful test
    shared_A, shared_B = shared.get_or_create_adapter(d_in, d_out)
    with torch.no_grad():
        nn.init.normal_(shared_B, std=0.1)

    gated = GatedLoRALinear(base, shared)
    # Set gate vectors to known nonzero values
    with torch.no_grad():
        gated.gate_u.fill_(0.5)
        gated.gate_v.copy_(torch.tensor([1.0, 2.0, 0.5, -1.0]))

    x = torch.randn(3, d_in)

    # Manual computation of paper formula
    with torch.no_grad():
        base_out = base(x)
        z = x @ shared_A.t()                   # (3, r)
        z = z * gated.gate_v                    # (3, r) element-wise
        z = z @ shared_B.t()                    # (3, d_out)
        z = z * gated.gate_u                    # (3, d_out) element-wise
        expected = base_out + z * (alpha / r)

    gated_out = gated(x)
    assert torch.allclose(gated_out, expected, atol=1e-5), \
        f"Max diff: {(gated_out - expected).abs().max().item()}"
    print("  [OK] Forward matches (a/r) * u * (B_s @ (v * (A_s @ x)))")


def test_importance_computation():
    """I_l = ||u_l||_2 + ||v_l||_2."""
    print("Test 5: Importance I_l computation...")
    d_in, d_out, r = 8, 16, 4
    base = nn.Linear(d_in, d_out, bias=False)
    shared = SharedLoRAParameters(r=r, lora_alpha=8.0)
    gated = GatedLoRALinear(base, shared)

    with torch.no_grad():
        gated.gate_u.copy_(torch.tensor([3.0, 4.0] + [0.0] * (d_out - 2)))
        gated.gate_v.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))

    I_l = gated.get_importance()
    expected = 5.0 + 1.0
    assert math.isclose(I_l, expected, abs_tol=1e-5), f"Expected {expected}, got {I_l}"
    print(f"  [OK] I_l = {I_l} (expected {expected})")


def test_get_gate_vectors():
    """get_gate_vectors returns detached 1D copies."""
    print("Test 6: get_gate_vectors returns 1D detached copies...")
    d_in, d_out, r = 8, 16, 4
    base = nn.Linear(d_in, d_out, bias=False)
    shared = SharedLoRAParameters(r=r, lora_alpha=8.0)
    gated = GatedLoRALinear(base, shared)

    u, v = gated.get_gate_vectors()
    assert u.dim() == 1 and u.shape[0] == d_out, f"u shape wrong: {u.shape}"
    assert v.dim() == 1 and v.shape[0] == r, f"v shape wrong: {v.shape}"
    assert not u.requires_grad, "u must be detached"
    assert not v.requires_grad, "v must be detached"
    u[0] = 999.0
    assert gated.gate_u[0].item() != 999.0, "Must be a copy, not a reference"
    print("  [OK] Returns detached 1D copies")


def test_mark_only_gates_trainable():
    """Only gate_u and gate_v should be trainable after marking."""
    print("Test 7: mark_only_gates_as_trainable...")
    d_in, d_out, r = 8, 16, 4

    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.extra_linear = nn.Linear(d_in, d_out)
            base = nn.Linear(d_in, d_out, bias=False)
            shared = SharedLoRAParameters(r=r, lora_alpha=8.0)
            self.gated = GatedLoRALinear(base, shared)

    model = MockModel()
    mark_only_gates_as_trainable(model)

    for n, p in model.named_parameters():
        if "gate_u" in n or "gate_v" in n:
            assert p.requires_grad, f"{n} should be trainable"
        else:
            assert not p.requires_grad, f"{n} should be frozen"
    print("  [OK] Only gate vectors are trainable")


def test_inject_with_shared_params():
    """inject_gate_matrices_into_model uses shared params correctly."""
    print("Test 8: Injection with shared params...")

    class MockBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(32, 32)
            self.v_proj = nn.Linear(32, 32)

    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([MockBlock(), MockBlock()])

    model = MockModel()
    shared = SharedLoRAParameters(r=4, lora_alpha=8.0)
    model, gated_modules = inject_gate_matrices_into_model(
        model, target_modules={"q_proj", "v_proj"}, shared_params=shared,
    )

    assert len(gated_modules) == 4, f"Expected 4 gated modules, got {len(gated_modules)}"
    for key, gm in gated_modules.items():
        assert isinstance(gm, GatedLoRALinear), f"{key} not GatedLoRALinear"
        assert gm.r == 4, f"{key} rank mismatch"
        assert gm.gate_u.shape == (32,), f"{key} gate_u shape wrong"
        assert gm.gate_v.shape == (4,), f"{key} gate_v shape wrong"

    keys = list(gated_modules.keys())
    A0, B0 = gated_modules[keys[0]].shared_params.get_or_create_adapter(32, 32)
    A1, B1 = gated_modules[keys[2]].shared_params.get_or_create_adapter(32, 32)
    assert A0 is A1, "Shared A_s must be same object"
    assert B0 is B1, "Shared B_s must be same object"
    print(f"  [OK] {len(gated_modules)} modules injected, shared params verified")


def test_gradient_flow():
    """Gradients must flow to gate_u and gate_v but not to base/shared params."""
    print("Test 9: Gradient flow...")
    d_in, d_out, r = 8, 16, 4
    base = nn.Linear(d_in, d_out, bias=False)
    shared = SharedLoRAParameters(r=r, lora_alpha=8.0)
    shared_A, shared_B = shared.get_or_create_adapter(d_in, d_out)
    with torch.no_grad():
        nn.init.normal_(shared_B, std=0.1)

    gated = GatedLoRALinear(base, shared)
    mark_only_gates_as_trainable(nn.Sequential(gated))

    x = torch.randn(2, d_in)
    out = gated(x)
    loss = out.sum()
    loss.backward()

    assert gated.gate_u.grad is not None, "gate_u must receive gradients"
    assert gated.gate_u.grad.abs().sum() > 0, "gate_u gradient should be nonzero"
    assert base.weight.grad is None or not base.weight.requires_grad, "base weight must be frozen"
    print("  [OK] Gradients flow to gate_u (and gate_v after first step)")


def test_bfloat16_forward_and_gradients():
    """Test 10: Explicit BFloat16 forward pass with FP32 parameters (Qwen2.5 requirement)."""
    print("Test 10: BFloat16 forward pass & gradient flow...")
    d_in, d_out, r = 16, 32, 4
    base = nn.Linear(d_in, d_out, bias=False).to(torch.bfloat16)
    shared = SharedLoRAParameters(r=r, lora_alpha=8.0)
    # Ensure shared adapter parameters start in FP32
    shared_A, shared_B = shared.get_or_create_adapter(d_in, d_out, dtype=torch.float32)
    with torch.no_grad():
        nn.init.normal_(shared_B, std=0.1)

    gated = GatedLoRALinear(base, shared)
    mark_only_gates_as_trainable(nn.Sequential(gated))

    # Input tensor x in BFloat16
    x = torch.randn(2, 5, d_in, dtype=torch.bfloat16)

    # Forward pass
    out = gated(x)
    assert out.dtype == torch.bfloat16, f"Output dtype must be BFloat16, got {out.dtype}"
    assert out.shape == (2, 5, d_out), f"Output shape mismatch: {out.shape}"

    # Backward pass
    loss = out.sum()
    loss.backward()

    # Parameter shapes and gradients check
    assert gated.gate_u.shape == (d_out,), "gate_u shape unchanged"
    assert gated.gate_v.shape == (r,), "gate_v shape unchanged"
    assert gated.gate_u.grad is not None, "gate_u must receive gradients in BF16 execution"
    assert gated.gate_u.grad.abs().sum() > 0, "gate_u gradient must be non-zero"
    print("  [OK] BFloat16 forward & gradient flow verified without dtype errors.")


if __name__ == "__main__":
    test_gate_vector_shapes()
    test_trainable_param_count()
    test_delta_w_zero_at_init()
    test_forward_computation()
    test_importance_computation()
    test_get_gate_vectors()
    test_mark_only_gates_trainable()
    test_inject_with_shared_params()
    test_gradient_flow()
    test_bfloat16_forward_and_gradients()
    print("\n" + "=" * 60)
    print("ALL CORRECTED GATED LORA TESTS PASSED!")
    print("=" * 60)
