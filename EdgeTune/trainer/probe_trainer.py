"""
EdgeTune/trainer/probe_trainer.py

Module implementing Probe Training for EdgeTune.
Reference: EdgeTune Paper - Section 4 (Probe Training & Importance Estimation).
Executes a fast probe training loop over N_probe steps to optimize diagonal gate
vectors (u_l, v_l) modulating shared LoRA parameters while keeping base LLM weights frozen.
"""

import math
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from EdgeTune.lora.gated_lora import (
    GatedLoRALinear,
    inject_gate_matrices_into_model,
    mark_only_gates_as_trainable,
)
from EdgeTune.lora.shared_lora import SharedLoRAParameters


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
        lora_alpha: float = 16.0,
        shared_params: Optional[SharedLoRAParameters] = None,
        weight_decay: float = 0.01,
        device: str = "cpu",
    ):
        self.raw_model = model
        self.target_modules = target_modules
        self.probe_rank = probe_rank
        self.probe_lr = probe_lr
        self.lora_alpha = lora_alpha
        self.weight_decay = weight_decay
        self.device = device

        # Create or use existing SharedLoRAParameters container
        if shared_params is None:
            self.shared_params = SharedLoRAParameters(r=self.probe_rank, lora_alpha=self.lora_alpha)
        else:
            self.shared_params = shared_params

        # Inject probe gate modules referencing shared LoRA parameters
        self.model, self.gated_modules = inject_gate_matrices_into_model(
            self.raw_model,
            target_modules=self.target_modules,
            shared_params=self.shared_params,
        )

        # [PAPER] Ensure shared adapter B_s matrices are initialized with non-zero values
        # so that probe gradient signals dL/du_l = (alpha/r) * B_s * (v_l * A_s * x) are non-zero.
        for adapter_container in self.shared_params.shared_adapters.values():
            if torch.all(adapter_container["lora_B"] == 0):
                nn.init.kaiming_uniform_(adapter_container["lora_B"], a=math.sqrt(5))

        self.model.to(self.device)

        # Freeze base parameters and shared LoRA parameters; unfreeze ONLY gate vectors u_l and v_l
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
            Dictionary mapping layer_id -> (u_l, v_l) trained 1D gate vector tensors.
        """
        import time

        self.model.train()
        step_count = 0
        data_iter = iter(dataloader)

        # Inspect model parameters and dtypes
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        req_grad_param_names = [n for n, p in self.model.named_parameters() if p.requires_grad]
        first_param = next(self.model.parameters(), None)
        model_dtype = first_param.dtype if first_param is not None else "unknown"

        # Peek first batch to get input dtype
        peek_batch = next(data_iter)
        data_iter = iter(dataloader)
        if isinstance(peek_batch, dict):
            sample_tensor = peek_batch["input_ids"]
        else:
            sample_tensor = peek_batch[0]
        input_dtype = sample_tensor.dtype

        def count_autograd_nodes(grad_fn):
            visited = set()
            queue = [grad_fn]
            while queue:
                fn = queue.pop(0)
                if fn is not None and fn not in visited:
                    visited.add(fn)
                    for next_fn, _ in getattr(fn, "next_functions", []):
                        if next_fn:
                            queue.append(next_fn)
            return len(visited)

        print("==================================================", flush=True)
        print("         PROBE TRAINER DIAGNOSTIC INFO            ", flush=True)
        print("==================================================", flush=True)
        print(f"Device: {self.device}", flush=True)
        print(f"Input Dtype: {input_dtype}", flush=True)
        print(f"Model Dtype: {model_dtype}", flush=True)
        print(f"Total Parameters: {total_params:,}", flush=True)
        print(f"Trainable Parameters: {trainable_params:,}", flush=True)
        print("==================================================", flush=True)

        print(f"Starting probe training for {num_probe_steps} steps...", flush=True)

        while step_count < num_probe_steps:
            step_count += 1
            print(f"\n================================", flush=True)
            print(f"PROBE STEP {step_count}", flush=True)
            print(f"================================", flush=True)

            t_batch_start = time.time()
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)
            t_batch = time.time() - t_batch_start
            print(f"BATCH LOADED (Fetch time: {t_batch:.4f}s)", flush=True)

            # Support dictionary batch (Transformers style) or tuple batch (input_ids, labels)
            if isinstance(batch, dict):
                input_ids = batch["input_ids"].to(self.device)
                labels = batch.get("labels", input_ids).to(self.device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)

                print("BEFORE FORWARD", flush=True)
                t_fwd_start = time.time()
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                if hasattr(outputs, "loss") and outputs.loss is not None:
                    loss = outputs.loss
                else:
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
                t_fwd = time.time() - t_fwd_start
                print("AFTER FORWARD", flush=True)
                print(f"Forward time: {t_fwd:.4f}s", flush=True)
            else:
                inputs, targets = batch[0].to(self.device), batch[1].to(self.device)
                print("BEFORE FORWARD", flush=True)
                t_fwd_start = time.time()
                outputs = self.model(inputs)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
                t_fwd = time.time() - t_fwd_start
                print("AFTER FORWARD", flush=True)
                print(f"Forward time: {t_fwd:.4f}s", flush=True)

            dag_node_count = count_autograd_nodes(loss.grad_fn)

            print(f"\nLoss:\n{loss.item():.6f}", flush=True)
            print(f"\nTrainable parameter count:\n{trainable_params:,}", flush=True)
            print(f"\nParameters requiring gradients:\n{req_grad_param_names}", flush=True)
            print(f"\nAutograd graph node count:\n{dag_node_count}", flush=True)

            self.optimizer.zero_grad()
            print("\nBEFORE BACKWARD", flush=True)
            t_bwd_start = time.time()
            loss.backward()
            t_bwd = time.time() - t_bwd_start
            print("AFTER BACKWARD", flush=True)
            print(f"\nBackward time:\n{t_bwd:.4f} seconds", flush=True)

            print("\nBEFORE OPTIMIZER", flush=True)
            t_opt_start = time.time()
            self.optimizer.step()
            t_opt = time.time() - t_opt_start
            print("AFTER OPTIMIZER", flush=True)
            print(f"Optimizer time: {t_opt:.4f}s", flush=True)

            if step_count % max(1, num_probe_steps // 5) == 0 or step_count == num_probe_steps:
                print(f"  Probe Step [{step_count}/{num_probe_steps}] - Loss: {loss.item():.4f}", flush=True)

        print("Probe training complete.", flush=True)

        # Collect trained 1D gate vectors (u_l, v_l) for each gated layer
        gate_matrices: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for layer_id, gated_module in self.gated_modules.items():
            gate_matrices[layer_id] = gated_module.get_gate_vectors()

        return gate_matrices

