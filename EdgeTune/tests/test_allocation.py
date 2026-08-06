"""
Test script for Three-Tier Adapter Allocation module (Step 8).
"""

import torch
import torch.nn as nn
from EdgeTune.gradcut.allocation import AdapterTier, allocate_adapter_tiers, apply_tier_allocation_to_model
from EdgeTune.lora.ordinary_lora import LoRALinear
from EdgeTune.lora.shared_lora import SharedLoRALinear


def test_allocation_partitioning():
    print("Testing allocate_adapter_tiers...")
    # 10 layers with descending scores
    scores = {f"layer_{i}": 1.0 - (i * 0.1) for i in range(10)}

    allocation = allocate_adapter_tiers(scores, p_dedicated=0.2, p_shared=0.5)

    dedicated_count = sum(1 for v in allocation.values() if v == AdapterTier.DEDICATED.value)
    shared_count = sum(1 for v in allocation.values() if v == AdapterTier.SHARED.value)
    none_count = sum(1 for v in allocation.values() if v == AdapterTier.NONE.value)

    assert dedicated_count == 2, f"Expected 2 dedicated layers, got {dedicated_count}"
    assert shared_count == 5, f"Expected 5 shared layers, got {shared_count}"
    assert none_count == 3, f"Expected 3 none layers, got {none_count}"
    print(f"  [OK] Partitioning check passed ({dedicated_count} Dedicated, {shared_count} Shared, {none_count} None).")


def test_apply_allocation_to_model():
    print("Testing apply_tier_allocation_to_model...")
    class MockLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(64, 64)
            self.v_proj = nn.Linear(64, 64)

    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.l0 = MockLayer()
            self.l1 = MockLayer()

    model = MockModel()
    allocation = {
        "l0.q_proj": AdapterTier.DEDICATED.value,
        "l0.v_proj": AdapterTier.SHARED.value,
        "l1.q_proj": AdapterTier.NONE.value,
        "l1.v_proj": AdapterTier.SHARED.value,
    }

    model, shared_params = apply_tier_allocation_to_model(model, allocation, r_dedicated=4, r_shared=4)

    # Check layer types
    assert isinstance(model.l0.q_proj, LoRALinear), "l0.q_proj must be LoRALinear (Dedicated)"
    assert isinstance(model.l0.v_proj, SharedLoRALinear), "l0.v_proj must be SharedLoRALinear (Shared)"
    assert isinstance(model.l1.q_proj, nn.Linear) and not isinstance(model.l1.q_proj, (LoRALinear, SharedLoRALinear)), "l1.q_proj must be base nn.Linear (None)"
    assert isinstance(model.l1.v_proj, SharedLoRALinear), "l1.v_proj must be SharedLoRALinear (Shared)"
    print("  [OK] Module type replacement check passed.")

    # Check shared tensor reference
    assert model.l0.v_proj.lora_A is model.l1.v_proj.lora_A, "Shared adapters must reference identical tensors"
    print("  [OK] Shared adapter binding check passed.")


if __name__ == "__main__":
    test_allocation_partitioning()
    test_apply_allocation_to_model()
    print("ALL STEP 8 TESTS PASSED SUCCESSFULLY!")
