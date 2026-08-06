"""
Test script for Ordinary LoRA module (Step 1).
"""

import torch
import torch.nn as nn
from EdgeTune.lora.ordinary_lora import LoRALinear, inject_lora_into_model, mark_only_lora_as_trainable

def test_lora_linear():
    print("Testing LoRALinear module...")
    torch.manual_seed(42)
    in_features, out_features = 128, 64
    r = 8
    alpha = 16.0

    base_layer = nn.Linear(in_features, out_features)
    lora_layer = LoRALinear(base_layer, r=r, lora_alpha=alpha)

    x = torch.randn(4, 16, in_features)
    
    # 1. Forward pass at init (Delta W is 0 because B=0)
    out_base = base_layer(x)
    out_lora = lora_layer(x)
    assert torch.allclose(out_base, out_lora, atol=1e-6), "At init, LoRA output should match base output."
    print("  [OK] Init output check passed.")

    # 2. Gradient flow check
    loss = out_lora.sum()
    loss.backward()
    assert lora_layer.lora_A.grad is not None, "Grad for lora_A should be computed."
    assert lora_layer.lora_B.grad is not None, "Grad for lora_B should be computed."
    assert lora_layer.base_layer.weight.grad is None, "Base weight should remain frozen."
    print("  [OK] Gradient flow check passed.")

    # 3. Merging check
    lora_layer.lora_B.data.normal_()
    out_unmerged = lora_layer(x)
    lora_layer.merge()
    out_merged = lora_layer(x)
    assert torch.allclose(out_unmerged, out_merged, atol=1e-5), "Merged output must match unmerged output."
    print("  [OK] Merge check passed.")

    lora_layer.unmerge()
    out_restored = lora_layer(x)
    assert torch.allclose(out_unmerged, out_restored, atol=1e-5), "Unmerge must restore original output."
    print("  [OK] Unmerge check passed.")

def test_injection_and_trainable_marking():
    print("Testing injection and parameter freezing...")
    class SimpleTransformerBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(64, 64)
            self.k_proj = nn.Linear(64, 64)
            self.v_proj = nn.Linear(64, 64)
            self.out_proj = nn.Linear(64, 64)

    model = SimpleTransformerBlock()
    inject_lora_into_model(model, target_modules={"q_proj", "v_proj"}, r=4, lora_alpha=8.0)

    assert isinstance(model.q_proj, LoRALinear), "q_proj should be LoRALinear"
    assert isinstance(model.v_proj, LoRALinear), "v_proj should be LoRALinear"
    assert isinstance(model.k_proj, nn.Linear) and not isinstance(model.k_proj, LoRALinear), "k_proj should remain nn.Linear"
    print("  [OK] Model injection check passed.")

    mark_only_lora_as_trainable(model)
    trainable_params = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(trainable_params) == 4, f"Expected 4 trainable tensors (lora_A, lora_B for q and v), got {len(trainable_params)}"
    for name in trainable_params:
        assert "lora_" in name, f"Trainable parameter {name} should be a LoRA parameter"
    print("  [OK] Mark trainable check passed.")

if __name__ == "__main__":
    test_lora_linear()
    test_injection_and_trainable_marking()
    print("ALL STEP 1 TESTS PASSED SUCCESSFULLY!")
