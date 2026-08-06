"""
Test script for GradCut Training module (Step 9).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from EdgeTune.gradcut.allocation import AdapterTier, apply_tier_allocation_to_model
from EdgeTune.lora.shared_lora import SharedLoRAParameters
from EdgeTune.trainer.gradcut_trainer import GradCutTrainer, find_cut_layer_index


def test_find_cut_layer_index():
    print("Testing find_cut_layer_index...")
    allocation = {
        "model.layers.0.self_attn.q_proj": AdapterTier.NONE.value,
        "model.layers.1.self_attn.q_proj": AdapterTier.NONE.value,
        "model.layers.2.self_attn.q_proj": AdapterTier.SHARED.value,
        "model.layers.3.self_attn.q_proj": AdapterTier.DEDICATED.value,
    }
    cut_idx = find_cut_layer_index(allocation)
    assert cut_idx == 2, f"Expected cut_idx 2, got {cut_idx}"
    print("  [OK] Cut layer index computation passed (l_cut = 2).")


class MockBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(32, 32)

    def forward(self, x):
        return self.q_proj(x)


class MockMultiLayerLLM(nn.Module):
    def __init__(self, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList([MockBlock() for _ in range(num_layers)])
        self.head = nn.Linear(32, 2)

    def forward(self, inputs):
        x = inputs
        for layer in self.layers:
            x = layer(x)
        x = x.mean(dim=1)
        return self.head(x)


def test_gradcut_trainer_loop():
    print("Testing GradCutTrainer execution...")
    torch.manual_seed(42)

    model = MockMultiLayerLLM(num_layers=4)

    # Layer 0: NONE, Layer 1: SHARED, Layer 2: DEDICATED, Layer 3: SHARED
    allocation = {
        "layers.0.q_proj": AdapterTier.NONE.value,
        "layers.1.q_proj": AdapterTier.SHARED.value,
        "layers.2.q_proj": AdapterTier.DEDICATED.value,
        "layers.3.q_proj": AdapterTier.SHARED.value,
    }

    shared_params = SharedLoRAParameters(r=4, lora_alpha=8.0)
    model, shared_params = apply_tier_allocation_to_model(model, allocation, r_dedicated=4, r_shared=4, shared_params=shared_params)

    inputs = torch.randn(16, 8, 32)
    targets = torch.randint(0, 2, (16,))
    dataset = TensorDataset(inputs, targets)
    dataloader = DataLoader(dataset, batch_size=4)

    trainer = GradCutTrainer(
        model=model,
        shared_params=shared_params,
        allocation=allocation,
        lr=1e-2,
        device="cpu",
    )

    assert trainer.cut_layer_idx == 1, f"Expected cut_layer_idx 1, got {trainer.cut_layer_idx}"

    loss_epoch1 = trainer.train_epoch(dataloader)
    print(f"  [OK] GradCut training epoch completed - Loss: {loss_epoch1:.4f}")

    trainer.remove_hooks()
    print("  [OK] Hooks removed cleanly.")


if __name__ == "__main__":
    test_find_cut_layer_index()
    test_gradcut_trainer_loop()
    print("ALL STEP 9 TESTS PASSED SUCCESSFULLY!")
