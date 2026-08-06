"""
Test script for Probe Trainer module (Step 4).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from EdgeTune.trainer.probe_trainer import ProbeTrainer

class MockLLMForSequenceClassification(nn.Module):
    def __init__(self, vocab_size=100, hidden_dim=64, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_ids=None, labels=None, **kwargs):
        if input_ids is None:
            input_ids = kwargs.get("inputs")
        x = self.embedding(input_ids)
        x = self.q_proj(x) + self.v_proj(x)
        x = x.mean(dim=1)
        logits = self.classifier(x)
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)
            return type("Output", (), {"loss": loss, "logits": logits})
        return logits

def test_probe_trainer():
    print("Testing ProbeTrainer...")
    torch.manual_seed(42)

    model = MockLLMForSequenceClassification()
    original_base_weight = model.q_proj.weight.clone()

    # Synthetic dataset
    inputs = torch.randint(0, 100, (32, 16))
    labels = torch.randint(0, 2, (32,))
    dataset = TensorDataset(inputs, labels)
    dataloader = DataLoader(dataset, batch_size=8)

    trainer = ProbeTrainer(
        model=model,
        target_modules={"q_proj", "v_proj"},
        probe_rank=4,
        probe_lr=1e-2,
        device="cpu",
    )

    # Check init status: U should be 0 before probe training
    for name, gated_layer in trainer.gated_modules.items():
        assert torch.all(gated_layer.gate_U == 0), f"Gate U in {name} should be zero at init"
    print("  [OK] Probe initial state verified.")

    # Execute probe training for 10 steps
    gate_dict = trainer.train_probe(dataloader, num_probe_steps=10)

    # Verify return dictionary contains all target layers
    assert "q_proj" in gate_dict and "v_proj" in gate_dict, "Gate dict must contain all target modules"
    print("  [OK] Gate dictionary returned correctly.")

    # Verify U has been updated (is now non-zero)
    for layer_id, (u_tensor, v_tensor) in gate_dict.items():
        assert torch.any(u_tensor != 0), f"Gate U in {layer_id} must be updated after probe training"
        print(f"  [OK] {layer_id} Gate U updated (max abs val: {u_tensor.abs().max().item():.4f}).")

    # Verify base weights remained completely frozen
    assert torch.equal(trainer.gated_modules["q_proj"].base_layer.weight, original_base_weight), \
        "Base layer weight must remain strictly unchanged!"
    print("  [OK] Base weight strict invariance check passed.")

if __name__ == "__main__":
    test_probe_trainer()
    print("ALL STEP 4 TESTS PASSED SUCCESSFULLY!")
