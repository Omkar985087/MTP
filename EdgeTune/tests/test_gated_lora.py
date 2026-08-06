"""
Test script for Gate matrices U and V module (Step 3).
"""

import torch
import torch.nn as nn
from EdgeTune.lora.gated_lora import GatedLoRALinear, inject_gate_matrices_into_model, mark_only_gates_as_trainable

def test_gated_lora_linear():
    print("Testing GatedLoRALinear module...")
    torch.manual_seed(42)
    in_features, out_features = 128, 64
    r_p = 8

    base_layer = nn.Linear(in_features, out_features)
    gated_layer = GatedLoRALinear(base_layer, probe_rank=r_p, layer_id="test_layer")

    x = torch.randn(4, in_features)

    # 1. Zero perturbation check at init (U = 0 => U * V = 0)
    out_base = base_layer(x)
    out_gated = gated_layer(x)
    assert torch.allclose(out_base, out_gated, atol=1e-6), "At init, GatedLoRA output must match base layer output."
    print("  [OK] Zero perturbation init check passed.")

    # 2. Frobenius norm check at init
    norm_u, norm_v = gated_layer.get_frobenius_norms()
    assert norm_u.item() == 0.0, "||U||_F should be 0 at init."
    assert norm_v.item() > 0.0, "||V||_F should be positive after initialization."
    print(f"  [OK] Frobenius norm check passed (||U||_F={norm_u.item():.4f}, ||V||_F={norm_v.item():.4f}).")

    # 3. Gradient flow check
    # Mutate gate_U to non-zero so gradient flows into gate_V as well
    gated_layer.gate_U.data.normal_()
    out = gated_layer(x)
    loss = out.sum()
    loss.backward()

    assert gated_layer.gate_U.grad is not None, "gate_U must receive gradient."
    assert gated_layer.gate_V.grad is not None, "gate_V must receive gradient."
    assert gated_layer.base_layer.weight.grad is None, "Base layer weight must remain frozen."
    print("  [OK] Gradient flow check passed.")

def test_injection_and_gate_freezing():
    print("Testing model gate injection and trainable parameters...")
    class MockTransformerBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(64, 64)
            self.k_proj = nn.Linear(64, 64)
            self.v_proj = nn.Linear(64, 64)

    model = MockTransformerBlock()
    model, gated_dict = inject_gate_matrices_into_model(
        model, target_modules={"q_proj", "v_proj"}, probe_rank=4
    )

    assert len(gated_dict) == 2, f"Expected 2 gated modules, got {len(gated_dict)}"
    assert isinstance(model.q_proj, GatedLoRALinear)
    assert isinstance(model.v_proj, GatedLoRALinear)
    print("  [OK] Gate injection check passed.")

    mark_only_gates_as_trainable(model)
    trainable_params = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(trainable_params) == 4, f"Expected 4 trainable gate tensors (U, V for q and v), got {len(trainable_params)}"
    for name in trainable_params:
        assert "gate_" in name, f"Parameter {name} should be a gate parameter"
    print("  [OK] Gate trainable parameter marking passed.")

if __name__ == "__main__":
    test_gated_lora_linear()
    test_injection_and_gate_freezing()
    print("ALL STEP 3 TESTS PASSED SUCCESSFULLY!")
