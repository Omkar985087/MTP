"""
EdgeTune/trainer/gradcut_trainer.py

Module implementing GradCut Training with gradient cutting at layer depth l_cut.
Reference: EdgeTune Paper - Section 5 (GradCut Fine-Tuning & Memory Reduction).

During fine-tuning, GradCut identifies the shallowest layer containing an active adapter l_cut.
It detaches hidden states prior to l_cut during the backward pass, completely eliminating 
activation gradient storage and backpropagation computation for all frozen layers 0 .. (l_cut - 1).
"""

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from EdgeTune.gradcut.allocation import AdapterTier
from EdgeTune.gradcut.cost_model import extract_layer_index
from EdgeTune.lora.shared_lora import SharedLoRAParameters


def find_cut_layer_index(allocation: Dict[str, str]) -> int:
    """
    Finds the shallowest (minimum index) layer that has an active adapter (Dedicated or Shared).
    
    Args:
        allocation: Dict mapping layer_id -> tier string ('dedicated', 'shared', 'none').
        
    Returns:
        0-indexed integer layer cut index l_cut. Returns 0 if layer 0 is adapted.
    """
    active_indices = []
    for layer_id, tier in allocation.items():
        if tier in (AdapterTier.DEDICATED.value, AdapterTier.SHARED.value):
            l_idx = extract_layer_index(layer_id)
            active_indices.append(l_idx)

    if not active_indices:
        return 0
    return min(active_indices)


def attach_gradient_cut_hook(model: nn.Module, cut_layer_idx: int) -> List[torch.utils.hooks.RemovableHandle]:
    """
    Attaches a pre-forward hook to layer at index cut_layer_idx to detach input hidden state tensors,
    truncating autograd graph propagation prior to cut_layer_idx.
    
    [PAPER] Section 5 (GradCut Fine-Tuning & Memory Reduction):
        Severing the autograd graph at l_cut prevents backpropagation into layers 0 .. (l_cut - 1),
        eliminating activation gradient memory retention and backward computation for frozen prefix blocks.
    
    Args:
        model: Backbone LLM.
        cut_layer_idx: Layer depth index l_cut.
        
    Returns:
        List of hook handles for removal after training.
    """
    if cut_layer_idx <= 0:
        return []

    # Find target transformer block module at layer index cut_layer_idx
    target_block = None
    candidates = []

    for name, module in model.named_modules():
        # Match common transformer block naming patterns: .layers.N, .h.N, layers.N, h.N, lN
        if (
            f".layers.{cut_layer_idx}" in name
            or f".h.{cut_layer_idx}" in name
            or name.endswith(f"layers.{cut_layer_idx}")
            or name.endswith(f"h.{cut_layer_idx}")
            or name == f"l{cut_layer_idx}"
            or name.endswith(f".l{cut_layer_idx}")
        ):
            candidates.append((name, module))

    if candidates:
        # Prefer module with self_attn / attention attribute if available, else pick shortest key (container)
        attn_candidates = [m for n, m in candidates if hasattr(m, "self_attn") or hasattr(m, "attention")]
        if attn_candidates:
            target_block = attn_candidates[0]
        else:
            candidates.sort(key=lambda x: len(x[0]))
            target_block = candidates[0][1]

    if target_block is None:
        print(f"Warning: Could not find block for cut_layer_idx {cut_layer_idx}. Autograd will rely on requires_grad=False.")
        return []

    def detach_hook(module, inputs):
        if isinstance(inputs, tuple) and len(inputs) > 0:
            first_input = inputs[0]
            if isinstance(first_input, torch.Tensor):
                # [PAPER] Section 5: Detach hidden state tensor at cut_layer_idx to sever autograd backward DAG below l_cut
                detached = first_input.detach().requires_grad_(True)
                return (detached,) + inputs[1:]
        return inputs

    handle = target_block.register_forward_pre_hook(detach_hook)
    print(f"Attached gradient cut hook at layer index {cut_layer_idx}.")
    return [handle]


class GradCutTrainer:
    """
    Trainer orchestrating GradCut fine-tuning on allocated models.
    """

    def __init__(
        self,
        model: nn.Module,
        shared_params: SharedLoRAParameters,
        allocation: Dict[str, str],
        lr: float = 5e-4,
        weight_decay: float = 0.01,
        device: str = "cpu",
        use_gradcut_hooks: bool = True,
    ):
        self.model = model
        self.shared_params = shared_params
        self.allocation = allocation
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = device

        self.cut_layer_idx = find_cut_layer_index(allocation)
        print(f"GradCut Trainer initialized. Cut layer index l_cut = {self.cut_layer_idx}.")

        self.hooks = []
        if use_gradcut_hooks and self.cut_layer_idx > 0:
            self.hooks = attach_gradient_cut_hook(self.model, self.cut_layer_idx)

        self.model.to(self.device)

        # Ensure shared parameters have requires_grad=True if SHARED tier is active
        has_shared_tier = any(tier == AdapterTier.SHARED.value for tier in allocation.values())
        if has_shared_tier:
            for p in self.shared_params.parameters():
                p.requires_grad = True

        # Collect all trainable parameters (Dedicated adapter parameters + Shared adapter parameters)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        # Add shared parameters if not already included
        for p in self.shared_params.parameters():
            if p.requires_grad and not any(p is tp for tp in trainable_params):
                trainable_params.append(p)

        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        print("========================================", flush=True)
        print("        GRADCUT VERIFICATION            ", flush=True)
        print("========================================", flush=True)
        print(f"Total layers:\nL = {len(allocation)}", flush=True)
        print("\nAllocation:", flush=True)
        num_dedicated = sum(1 for t in allocation.values() if t == AdapterTier.DEDICATED.value)
        num_shared = sum(1 for t in allocation.values() if t == AdapterTier.SHARED.value)
        num_none = sum(1 for t in allocation.values() if t == AdapterTier.NONE.value)
        print(f"Dedicated = {num_dedicated}", flush=True)
        print(f"Shared = {num_shared}", flush=True)
        print(f"None = {num_none}", flush=True)
        print(f"\nl_cut:\n{self.cut_layer_idx}", flush=True)
        if self.cut_layer_idx > 0 and self.hooks:
            print(f"\nHook attached to:\nmodel.layers[{self.cut_layer_idx}]", flush=True)
        else:
            print(f"\nHook attached to:\nNone (l_cut = {self.cut_layer_idx})", flush=True)
        print("========================================", flush=True)

    def train_epoch(self, dataloader: DataLoader) -> float:
        """
        Executes one epoch of GradCut fine-tuning.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in dataloader:
            if isinstance(batch, dict):
                input_ids = batch["input_ids"].to(self.device)
                labels = batch.get("labels", input_ids).to(self.device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                if hasattr(outputs, "loss"):
                    loss = outputs.loss
                else:
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
            else:
                inputs, targets = batch[0].to(self.device), batch[1].to(self.device)
                outputs = self.model(inputs)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(1, num_batches)
        return avg_loss

    def remove_hooks(self):
        """
        Removes attached gradient cut handles.
        """
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()
