"""
EdgeTune/trainer/probe_trainer.py

Module implementing Probe Training for EdgeTune.
Reference: EdgeTune Paper - Section 4 (Probe Training & Importance Estimation).
Executes a fast probe training loop over N_probe steps to optimize gate matrices (U_l, V_l)
while keeping base LLM weights frozen.
"""

from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from EdgeTune.lora.gated_lora import (
    GatedLoRALinear,
    inject_gate_matrices_into_model,
    mark_only_gates_as_trainable,
)


class ProbeTrainer:
    """
    Trainer responsible for executing probe training to measure layer-wise parameter sensitivity.
    """

    def __init__(
        self,
        model: nn.Module,
        target_modules: Set[str],
        probe_rank: int = 8,
        probe_lr: float = 1e-3,
        weight_decay: float = 0.01,
        device: str = "cpu",
    ):
        self.raw_model = model
        self.target_modules = target_modules
        self.probe_rank = probe_rank
        self.probe_lr = probe_lr
        self.weight_decay = weight_decay
        self.device = device

        # Inject gate matrices into model
        self.model, self.gated_modules = inject_gate_matrices_into_model(
            self.raw_model,
            target_modules=self.target_modules,
            probe_rank=self.probe_rank,
        )
        self.model.to(self.device)

        # Freeze base parameters and keep only gate matrices trainable
        mark_only_gates_as_trainable(self.model)

        # Prepare optimizer for gate parameters only
        gate_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            gate_params,
            lr=self.probe_lr,
            weight_decay=self.weight_decay,
        )

    def train_probe(
        self,
        dataloader: DataLoader,
        num_probe_steps: int = 50,
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Executes N_probe steps of probe training on task dataset batches.
        
        Args:
            dataloader: PyTorch DataLoader supplying task input batches.
            num_probe_steps: Total gradient update steps for probing.
            
        Returns:
            Dictionary mapping layer_id -> (U_l, V_l) trained gate tensors.
        """
        self.model.train()
        step_count = 0
        data_iter = iter(dataloader)

        print(f"Starting probe training for {num_probe_steps} steps...")
        while step_count < num_probe_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            # Support dictionary batch (Transformers style) or tuple batch (input_ids, labels)
            if isinstance(batch, dict):
                input_ids = batch["input_ids"].to(self.device)
                labels = batch.get("labels", input_ids).to(self.device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)
                
                # Check if model returns CausalLMOutput with loss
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
                loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            step_count += 1
            if step_count % max(1, num_probe_steps // 5) == 0 or step_count == num_probe_steps:
                print(f"  Probe Step [{step_count}/{num_probe_steps}] - Loss: {loss.item():.4f}")

        print("Probe training complete.")

        # Collect trained U_l and V_l gate matrices
        gate_matrices: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for layer_id, gated_module in self.gated_modules.items():
            gate_matrices[layer_id] = (
                gated_module.gate_U.detach().clone(),
                gated_module.gate_V.detach().clone(),
            )

        return gate_matrices
