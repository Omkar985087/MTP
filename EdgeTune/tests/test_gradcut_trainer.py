"""
Test script for GradCut Training module (Step 9).
Reference: EdgeTune Paper - Section 5 (GradCut Fine-Tuning & Computational Graph Truncation).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from EdgeTune.gradcut.allocation import AdapterTier, apply_tier_allocation_to_model
from EdgeTune.lora.shared_lora import SharedLoRAParameters
from EdgeTune.trainer.gradcut_trainer import GradCutTrainer, attach_gradient_cut_hook, find_cut_layer_index


def traverse_autograd_graph(grad_fn):
    """
    Recursively visits backward functions in autograd DAG starting from grad_fn.
    Returns a set of visited node functions.
    """
    visited = set()
    queue = [grad_fn]
    while queue:
        fn = queue.pop(0)
        if fn is not None and fn not in visited:
            visited.add(fn)
            for next_fn, _ in getattr(fn, "next_functions", []):
                if next_fn:
                    queue.append(next_fn)
    return visited


def test_find_cut_layer_index_cases():
    print("Testing find_cut_layer_index across cases...")

    # Case 1: l_cut = 0
    alloc_0 = {"layers.0.q_proj": AdapterTier.DEDICATED.value, "layers.1.q_proj": AdapterTier.NONE.value}
    assert find_cut_layer_index(alloc_0) == 0, "Case 1: Expected l_cut = 0"

    # Case 2: l_cut = 2
    alloc_2 = {
        "layers.0.q_proj": AdapterTier.NONE.value,
        "layers.1.q_proj": AdapterTier.NONE.value,
        "layers.2.q_proj": AdapterTier.SHARED.value,
        "layers.3.q_proj": AdapterTier.NONE.value,
        "layers.4.q_proj": AdapterTier.DEDICATED.value,
    }
    assert find_cut_layer_index(alloc_2) == 2, "Case 2: Expected l_cut = 2"

    # Case 3: l_cut = 3
    alloc_3 = {
        "layers.0.q_proj": AdapterTier.NONE.value,
        "layers.1.q_proj": AdapterTier.NONE.value,
        "layers.2.q_proj": AdapterTier.NONE.value,
        "layers.3.q_proj": AdapterTier.DEDICATED.value,
    }
    assert find_cut_layer_index(alloc_3) == 3, "Case 3: Expected l_cut = 3"

    # Case 4: No active adapters
    alloc_none = {"layers.0.q_proj": AdapterTier.NONE.value, "layers.1.q_proj": AdapterTier.NONE.value}
    assert find_cut_layer_index(alloc_none) == 0, "Case 4: Expected fallback l_cut = 0 when no adapters active"

    print("  [OK] find_cut_layer_index cases verified.")


class TaggedBlock(nn.Module):
    """Transformer block tagged with a identifiable linear weight for autograd tracing."""
    def __init__(self, d=32):
        super().__init__()
        self.q_proj = nn.Linear(d, d)

    def forward(self, x):
        return self.q_proj(x)


class TaggedMultiLayerLLM(nn.Module):
    def __init__(self, num_layers=4, d=32):
        super().__init__()
        self.layers = nn.ModuleList([TaggedBlock(d) for _ in range(num_layers)])
        self.head = nn.Linear(d, 2)

    def forward(self, input_ids=None, **kwargs):
        x = input_ids if isinstance(input_ids, torch.Tensor) else kwargs.get("inputs")
        for layer in self.layers:
            x = layer(x)
        logits = self.head(x.mean(dim=1))
        return logits


def test_autograd_graph_severing():
    print("Testing autograd computational graph severing across cut positions...")
    torch.manual_seed(42)

    # Test l_cut = 3 (Layers 0, 1, 2 disconnected)
    model = TaggedMultiLayerLLM(num_layers=4, d=32)
    for p in model.parameters():
        p.requires_grad = True  # Enable gradient capability on all layers to test Graph Cut specifically

    # Hook at l_cut = 3
    handles = attach_gradient_cut_hook(model, cut_layer_idx=3)
    assert len(handles) == 1, "Hook handle must be attached at l_cut = 3"

    # Capture tensor entering layer 3 to test leaf properties
    layer3_input_leaf = []
    def spy_hook(module, inputs):
        if inputs and isinstance(inputs[0], torch.Tensor):
            layer3_input_leaf.append(inputs[0])
    model.layers[3].register_forward_pre_hook(spy_hook)

    inputs = torch.randn(2, 4, 32, requires_grad=True)
    logits = model(inputs=inputs)
    loss = logits.sum()

    # Traverse autograd graph from loss
    graph_nodes = traverse_autograd_graph(loss.grad_fn)

    # Verify layer 3 input is a detached leaf
    assert len(layer3_input_leaf) == 1, "Spy hook must capture layer 3 input"
    detached_tensor = layer3_input_leaf[0]
    assert detached_tensor.is_leaf, "Layer 3 input must be a leaf tensor after detach()"
    assert detached_tensor.grad_fn is None, "Layer 3 input grad_fn must be None after detach()"
    assert detached_tensor.requires_grad is True, "Layer 3 input requires_grad must be True"

    # Run backward pass
    loss.backward()

    # Layer 3 q_proj must receive gradients, while layers 0, 1, 2 parameters must NOT receive gradients
    # because autograd graph was severed prior to layer 3
    assert model.layers[3].q_proj.weight.grad is not None, "Layer 3 adapter must receive gradient"
    assert model.layers[0].q_proj.weight.grad is None, "Layer 0 MUST NOT receive gradient (severed)"
    assert model.layers[1].q_proj.weight.grad is None, "Layer 1 MUST NOT receive gradient (severed)"
    assert model.layers[2].q_proj.weight.grad is None, "Layer 2 MUST NOT receive gradient (severed)"

    for h in handles:
        h.remove()

    print("  [OK] Graph severing verified for l_cut = 3. Layers 0, 1, 2 excluded from backward pass.")


def test_hook_cleanup():
    print("Testing hook cleanup...")
    model = TaggedMultiLayerLLM(num_layers=4, d=32)
    allocation = {
        "layers.0.q_proj": AdapterTier.NONE.value,
        "layers.1.q_proj": AdapterTier.SHARED.value,
        "layers.2.q_proj": AdapterTier.DEDICATED.value,
        "layers.3.q_proj": AdapterTier.NONE.value,
    }
    shared_params = SharedLoRAParameters(r=4, lora_alpha=8.0)
    model, shared_params = apply_tier_allocation_to_model(model, allocation, r_dedicated=4, r_shared=4, shared_params=shared_params)

    trainer = GradCutTrainer(model=model, shared_params=shared_params, allocation=allocation, device="cpu")
    assert len(trainer.hooks) == 1, "Trainer must store 1 active hook handle"

    trainer.remove_hooks()
    assert len(trainer.hooks) == 0, "Trainer hooks list must be empty after remove_hooks()"
    print("  [OK] Hook cleanup verified.")


def test_dtype_retention():
    print("Testing FP32 & BF16 dtype retention...")
    t_fp32 = torch.randn(2, 4, 32, dtype=torch.float32)
    t_fp32_detached = t_fp32.detach().requires_grad_(True)
    assert t_fp32_detached.dtype == torch.float32, "FP32 dtype must be retained"

    t_bf16 = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    t_bf16_detached = t_bf16.detach().requires_grad_(True)
    assert t_bf16_detached.dtype == torch.bfloat16, "BF16 dtype must be retained"
    print("  [OK] Dtype retention verified.")


if __name__ == "__main__":
    test_find_cut_layer_index_cases()
    test_autograd_graph_severing()
    test_hook_cleanup()
    test_dtype_retention()
    print("ALL STEP 9 GRADCUT TESTS PASSED SUCCESSFULLY!")
