"""
Test script for Shared LoRA Adapter module (Step 2).
"""

import torch
import torch.nn as nn
from EdgeTune.lora.shared_lora import SharedLoRALinear, SharedLoRAParameters, inject_shared_lora_into_model

def test_shared_lora_parameter_sharing():
    print("Testing SharedLoRA parameter sharing...")
    torch.manual_seed(42)
    in_features, out_features = 128, 64
    r = 8

    shared_params = SharedLoRAParameters(r=r, lora_alpha=16.0)
    layer1 = SharedLoRALinear(nn.Linear(in_features, out_features), shared_params)
    layer2 = SharedLoRALinear(nn.Linear(in_features, out_features), shared_params)

    # Check parameter equality
    assert layer1.lora_A is layer2.lora_A, "lora_A must be identical tensor object across layers"
    assert layer1.lora_B is layer2.lora_B, "lora_B must be identical tensor object across layers"
    print("  [OK] Parameter identity check passed.")

    # Forward pass and parameter update test
    x1 = torch.randn(2, in_features)
    x2 = torch.randn(2, in_features)

    out1_before = layer1(x1)
    out2_before = layer2(x2)

    # Mutate shared B tensor
    layer1.lora_B.data.add_(1.0)

    out1_after = layer1(x1)
    out2_after = layer2(x2)

    assert not torch.allclose(out1_before, out1_after), "Layer 1 output must change after adapter update"
    assert not torch.allclose(out2_before, out2_after), "Layer 2 output must also change after adapter update"
    print("  [OK] Shared mutation update check passed.")

def test_shared_lora_injection():
    print("Testing SharedLoRA model injection...")
    class MockTransformerBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(64, 64)
            self.k_proj = nn.Linear(64, 64)
            self.v_proj = nn.Linear(64, 64)
            self.o_proj = nn.Linear(64, 64)

    class MockLLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = MockTransformerBlock()
            self.layer2 = MockTransformerBlock()

    model = MockLLM()
    model, shared_params = inject_shared_lora_into_model(
        model, target_modules={"q_proj", "v_proj"}, r=4, lora_alpha=8.0
    )

    # Check injection
    assert isinstance(model.layer1.q_proj, SharedLoRALinear)
    assert isinstance(model.layer2.q_proj, SharedLoRALinear)
    assert isinstance(model.layer1.v_proj, SharedLoRALinear)
    assert isinstance(model.layer2.v_proj, SharedLoRALinear)
    print("  [OK] Model injection check passed.")

    # Check total trainable parameter size
    trainable_params = list(shared_params.parameters())
    # Should contain exactly one lora_A (4x64) and one lora_B (64x4)
    total_trainable_numel = sum(p.numel() for p in trainable_params)
    expected_numel = (4 * 64) + (64 * 4)
    assert total_trainable_numel == expected_numel, f"Expected {expected_numel} parameters, got {total_trainable_numel}"
    print(f"  [OK] Parameter footprint verification passed ({total_trainable_numel} shared params across 4 layers).")

    # Backward gradient flow test
    x = torch.randn(2, 10, 64)
    loss = model.layer1.q_proj(x).sum() + model.layer2.v_proj(x).sum()
    loss.backward()

    assert shared_params.shared_adapters["adapter_64_64"]["lora_A"].grad is not None
    assert shared_params.shared_adapters["adapter_64_64"]["lora_B"].grad is not None
    print("  [OK] Gradient flow check passed.")

if __name__ == "__main__":
    test_shared_lora_parameter_sharing()
    test_shared_lora_injection()
    print("ALL STEP 2 TESTS PASSED SUCCESSFULLY!")
