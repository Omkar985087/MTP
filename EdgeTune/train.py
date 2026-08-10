r"""
EdgeTune/train.py

Main entry point for training the EdgeTune framework.
Orchestrates the complete pipeline:
    1. Base Model & Dataset Loading
    2. Adaptive Re-tuning Check (Section 6): Evaluate model release drift ||R_t||_F vs K*||\Delta \theta||_F
    3. Probe Training (Section 4): Optimize diagonal gate vectors u_l, v_l
    4. Layer-wise Importance Calculation: I_l = ||u_l||_F + ||v_l||_F
    5. Gradient-Cost Estimation: C_l = (L - l) / L
    6. Net Benefit Score Computation: S_l = w_I * I_l - w_C * C_l
    7. Three-Tier Adapter Allocation (Section 5): DEDICATED (statistical outlier), SHARED, NONE
    8. GradCut Fine-Tuning (Section 5): Autograd graph cutting at cut layer depth l_cut
    9. Adapter Patch Isolating & Saving: Save lightweight adapter parameters \Delta \theta
    10. Post-Training Validation Evaluation: Report accuracy, F1, and loss
"""

import argparse
import json
import os
import time
from typing import Dict, Set, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from EdgeTune.datasets.loader import load_edgetune_dataset
from EdgeTune.gradcut.allocation import AdapterTier, allocate_adapter_tiers, apply_tier_allocation_to_model
from EdgeTune.gradcut.cost_model import estimate_layer_gradient_cost, extract_layer_index
from EdgeTune.gradcut.importance import compute_layer_importance
from EdgeTune.gradcut.score import compute_net_benefit_scores
from EdgeTune.lora.shared_lora import SharedLoRAParameters
from EdgeTune.retraining.adaptive_retuning import AdaptiveRetuningMonitor, compute_adapter_patch_norm
from EdgeTune.trainer.gradcut_trainer import GradCutTrainer
from EdgeTune.trainer.probe_trainer import ProbeTrainer
from EdgeTune.utils.metrics import evaluate_model


def parse_args():
    parser = argparse.ArgumentParser(description="EdgeTune Complete Training Pipeline")
    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen2.5-0.5B", help="Pretrained LLM backbone")
    parser.add_argument("--prev_model_path", type=str, default=None, help="Path to previous model release checkpoint for drift evaluation")
    parser.add_argument("--prev_patch_path", type=str, default=None, help="Path to previous adapter patch checkpoint for patch reuse")
    parser.add_argument("--dataset_name", type=str, default="sst2", choices=["boolq", "mrpc", "rte", "sst2"], help="Task dataset")
    parser.add_argument("--probe_steps", type=int, default=30, help="Number of probe training steps")
    parser.add_argument("--probe_lr", type=float, default=1e-3, help="Learning rate for probe gate vectors u and v")
    parser.add_argument("--probe_rank", type=int, default=4, help="Rank of probe gate matrices")
    parser.add_argument("--ft_epochs", type=int, default=2, help="Number of GradCut fine-tuning epochs")
    parser.add_argument("--ft_lr", type=float, default=5e-4, help="Learning rate for GradCut fine-tuning")
    parser.add_argument("--r_dedicated", type=int, default=8, help="Rank for Dedicated LoRA adapters")
    parser.add_argument("--r_shared", type=int, default=8, help="Rank for Shared LoRA adapters")
    parser.add_argument("--lora_alpha", type=float, default=16.0, help="LoRA scaling alpha")
    parser.add_argument("--p_dedicated", type=float, default=0.2, help="Fallback proportion of Dedicated adapters")
    parser.add_argument("--p_shared", type=float, default=0.5, help="Target proportion of Shared adapters")
    parser.add_argument("--w_I", type=float, default=1.0, help="Weight for importance score I_l")
    parser.add_argument("--w_C", type=float, default=0.5, help="Weight for gradient cost penalty C_l")
    parser.add_argument("--K", type=float, default=1.5, help="Adaptive re-tuning threshold multiplier")
    parser.add_argument("--use_mock_model", action="store_true", help="Use lightweight synthetic LLM for testing")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--max_train_samples", type=int, default=64, help="Cap train samples for fast execution")
    parser.add_argument("--max_val_samples", type=int, default=32, help="Cap validation samples")
    parser.add_argument("--output_dir", type=str, default="c:/Users/Omkar Kadam/Desktop/MTp/EdgeTune/experiments/output", help="Output checkpoint directory")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device")
    return parser.parse_args()


def get_target_modules_for_model(model: nn.Module) -> Set[str]:
    """
    Identifies target linear layer suffixes present in backbone model.
    """
    target_names = {"q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    found_targets = set()
    for name, module in model.named_modules():
        for target in target_names:
            if name.endswith(target) and isinstance(module, nn.Linear):
                found_targets.add(target)
    if not found_targets:
        found_targets = {"q_proj", "v_proj"}
    return found_targets


def save_adapter_patch(
    model: nn.Module,
    shared_params: SharedLoRAParameters,
    output_path: str,
) -> Dict[str, torch.Tensor]:
    """
    Extracts and saves lightweight adapter-only parameters (Delta theta).
    
    [PAPER] Section 6: Isolates dedicated LoRA parameters and shared LoRA parameters
    to allow lightweight patch storage and transmission.
    """
    patch_state_dict: Dict[str, torch.Tensor] = {}

    # Extract dedicated LoRA adapter parameters
    for name, param in model.named_parameters():
        if "lora_" in name or "shared_" in name:
            patch_state_dict[f"model.{name}"] = param.detach().cpu()

    # Extract shared parameters container state dict
    for name, param in shared_params.named_parameters():
        patch_state_dict[f"shared_params.{name}"] = param.detach().cpu()

    torch.save(patch_state_dict, output_path)
    return patch_state_dict


def run_edgetune_pipeline(args):
    start_time = time.time()
    print("==================================================================")
    print(f"       EdgeTune Training Pipeline | Dataset: {args.dataset_name.upper()}")
    print("==================================================================")

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load Tokenizer & Backbone Model
    print(f"\n[Phase 1] Loading Model: {args.model_name_or_path}...")
    if args.use_mock_model:
        class MockLLM(nn.Module):
            def __init__(self):
                super().__init__()
                class Block(nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.q_proj = nn.Linear(32, 32)
                        self.v_proj = nn.Linear(32, 32)
                    def forward(self, x): return self.q_proj(x) + self.v_proj(x)
                self.layers = nn.ModuleList([Block() for _ in range(4)])
                self.classifier = nn.Linear(32, 2)
            def forward(self, input_ids=None, labels=None, **kwargs):
                x = torch.randn(input_ids.size(0), input_ids.size(1), 32, device=input_ids.device)
                for l in self.layers: x = l(x)
                logits = self.classifier(x.mean(dim=1))
                if labels is not None:
                    loss = nn.functional.cross_entropy(logits, labels)
                    return type("Output", (), {"loss": loss, "logits": logits})
                return logits
        model = MockLLM()
        class DummyTokenizer:
            vocab_size = 1000
            pad_token = 0
            eos_token = 0
            def __call__(self, *args, **kwargs): pass
        tokenizer = DummyTokenizer()
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForSequenceClassification.from_pretrained(
                args.model_name_or_path,
                num_labels=2,
                trust_remote_code=True,
            )
            if tokenizer.pad_token_id is not None:
                model.config.pad_token_id = tokenizer.pad_token_id
        except Exception as e:
            print(f"Warning: Could not load '{args.model_name_or_path}' ({e}). Creating mock LLM.")
            class MockLLM(nn.Module):
                def __init__(self):
                    super().__init__()
                    class Block(nn.Module):
                        def __init__(self):
                            super().__init__()
                            self.q_proj = nn.Linear(32, 32)
                            self.v_proj = nn.Linear(32, 32)
                        def forward(self, x): return self.q_proj(x) + self.v_proj(x)
                    self.layers = nn.ModuleList([Block() for _ in range(4)])
                    self.classifier = nn.Linear(32, 2)
                def forward(self, input_ids=None, labels=None, **kwargs):
                    x = torch.randn(input_ids.size(0), input_ids.size(1), 32, device=input_ids.device)
                    for l in self.layers: x = l(x)
                    logits = self.classifier(x.mean(dim=1))
                    if labels is not None:
                        loss = nn.functional.cross_entropy(logits, labels)
                        return type("Output", (), {"loss": loss, "logits": logits})
                    return logits
            model = MockLLM()
            class DummyTokenizer:
                vocab_size = 1000
                pad_token = 0
                eos_token = 0
                def __call__(self, *args, **kwargs): pass
            tokenizer = DummyTokenizer()

    target_modules = get_target_modules_for_model(model)
    print(f"Identified Target Modules: {target_modules}")

    # 2. Load Dataset
    print(f"\n[Phase 2] Loading Dataset: {args.dataset_name}...")
    train_loader, val_loader = load_edgetune_dataset(
        dataset_name=args.dataset_name,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )

    # 3. Adaptive Re-tuning Check (Section 6)
    monitor = AdaptiveRetuningMonitor(K=args.K)
    should_retune = True

    if args.prev_model_path and os.path.exists(args.prev_model_path):
        print("\n[Phase 3 - Section 6] Evaluating Model Release Parameter Drift ||R_t||_F...")
        prev_state = torch.load(args.prev_model_path, map_location="cpu")
        monitor.prev_theta_state = prev_state

        if args.prev_patch_path and os.path.exists(args.prev_patch_path):
            prev_patch = torch.load(args.prev_patch_path, map_location="cpu")
            patch_tensors = list(prev_patch.values())
            if patch_tensors:
                monitor.baseline_delta_theta = max(1e-6, torch.linalg.norm(torch.cat([t.flatten() for t in patch_tensors]), ord=2).item())

        should_retune, r_t_norm, threshold = monitor.evaluate_model_release_drift(model)
        print(f"  Model Parameter Drift ||R_t||_F: {r_t_norm:.4f}")
        print(f"  Re-tuning Threshold (K*||Delta theta||): {threshold:.4f}")
        if not should_retune:
            print("  [Decision] Drift <= Threshold. Reusing existing personalization patch (Skipping GradCut re-tuning).")
        else:
            print("  [Decision] Drift > Threshold. Triggering full GradCut probe & re-tuning pipeline.")

    if not should_retune and args.prev_patch_path and os.path.exists(args.prev_patch_path):
        # Patch Reuse Path
        print("\n[Phase 4] Reusing Existing Adapter Patch...")
        shared_params = SharedLoRAParameters(r=args.r_shared, lora_alpha=args.lora_alpha)
        # Load tier allocation if saved
        tier_alloc_path = os.path.join(os.path.dirname(args.prev_patch_path), "tier_allocation.json")
        if os.path.exists(tier_alloc_path):
            with open(tier_alloc_path, "r") as f:
                allocation = json.load(f)
        else:
            allocation = {f"layer_{i}": AdapterTier.SHARED.value for i in range(4)}

        model, shared_params = apply_tier_allocation_to_model(
            model=model, allocation=allocation, r_dedicated=args.r_dedicated, r_shared=args.r_shared, lora_alpha=args.lora_alpha,
        )
        patch_weights = torch.load(args.prev_patch_path, map_location=args.device)
        model.load_state_dict(patch_weights, strict=False)
    else:
        # Full GradCut Re-tuning Path
        probe_start = time.time()
        print(f"\n[Phase 4 - Step 4] Probe Training ({args.probe_steps} steps)...")
        probe_trainer = ProbeTrainer(
            model=model,
            target_modules=target_modules,
            probe_rank=args.probe_rank,
            probe_lr=args.probe_lr,
            lora_alpha=args.lora_alpha,
            device=args.device,
        )
        gate_matrices = probe_trainer.train_probe(train_loader, num_probe_steps=args.probe_steps)
        probe_time = time.time() - probe_start

        # Importance & Gradient Cost
        print("\n[Phase 5 - Step 5] Computing Layer Importance I_l...")
        importance_scores = compute_layer_importance(gate_matrices, normalize=True)

        print("[Phase 5 - Step 6] Estimating Gradient Cost C_l based on depth...")
        layer_indices = [extract_layer_index(k) for k in gate_matrices.keys()]
        total_layers = max(1, max(layer_indices) + 1) if layer_indices else 1
        gradient_costs = estimate_layer_gradient_cost(gate_matrices.keys(), total_layers=total_layers, normalize=True)

        print("[Phase 5 - Step 7] Computing Net Benefit Scores S_l = w_I * I_l - w_C * C_l...")
        net_scores = compute_net_benefit_scores(importance_scores, gradient_costs, w_I=args.w_I, w_C=args.w_C)

        # Three-Tier Statistical Outlier Allocation (Section 5)
        print("\n[Phase 6 - Step 8] Partitioning Three-Tier Adapter Allocation...")
        allocation = allocate_adapter_tiers(
            scores=net_scores,
            importance_scores=importance_scores,
            p_dedicated=args.p_dedicated,
            p_shared=args.p_shared,
            k=args.K,
            use_statistical_dedicated=True,
        )

        dedicated_count = sum(1 for v in allocation.values() if v == AdapterTier.DEDICATED.value)
        shared_count = sum(1 for v in allocation.values() if v == AdapterTier.SHARED.value)
        none_count = sum(1 for v in allocation.values() if v == AdapterTier.NONE.value)
        print(f"Allocation Summary: {dedicated_count} Dedicated, {shared_count} Shared, {none_count} None.")

        model, shared_params = apply_tier_allocation_to_model(
            model=probe_trainer.model,
            allocation=allocation,
            r_dedicated=args.r_dedicated,
            r_shared=args.r_shared,
            lora_alpha=args.lora_alpha,
            shared_params=probe_trainer.shared_params,
        )

        # GradCut Fine-Tuning (Section 5)
        ft_start = time.time()
        print(f"\n[Phase 7 - Step 9] Executing GradCut Fine-Tuning for {args.ft_epochs} Epochs...")
        gradcut_trainer = GradCutTrainer(
            model=model,
            shared_params=shared_params,
            allocation=allocation,
            lr=args.ft_lr,
            device=args.device,
        )

        for epoch in range(1, args.ft_epochs + 1):
            epoch_loss = gradcut_trainer.train_epoch(train_loader)
            print(f"  Epoch [{epoch}/{args.ft_epochs}] - Fine-tuning Loss: {epoch_loss:.4f}")

        gradcut_trainer.remove_hooks()
        ft_time = time.time() - ft_start

    # Post-Training Validation Evaluation
    print("\n[Phase 8] Running Validation Evaluation...")
    eval_results = evaluate_model(model, val_loader, device=args.device)
    print(f"  Validation Results: Accuracy={eval_results['accuracy']:.4f}, F1={eval_results['f1']:.4f}, Loss={eval_results['loss']:.4f}")

    # Save Checkpoints & Adapter Patch
    print(f"\n[Phase 9] Saving Checkpoints and Lightweight Adapter Patch to {args.output_dir}...")
    torch.save(model.state_dict(), os.path.join(args.output_dir, "edgetune_full_model.pt"))
    torch.save(shared_params.state_dict(), os.path.join(args.output_dir, "shared_params.pt"))
    save_adapter_patch(model, shared_params, os.path.join(args.output_dir, "adapter_patch.pt"))

    with open(os.path.join(args.output_dir, "tier_allocation.json"), "w") as f:
        json.dump(allocation, f, indent=2)

    total_time = time.time() - start_time
    summary = {
        "dataset": args.dataset_name,
        "eval_accuracy": eval_results["accuracy"],
        "eval_f1": eval_results["f1"],
        "eval_loss": eval_results["loss"],
        "total_time_seconds": total_time,
        "allocation": allocation,
    }
    with open(os.path.join(args.output_dir, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nEdgeTune Pipeline Completed in {total_time:.2f}s!")


if __name__ == "__main__":
    args = parse_args()
    run_edgetune_pipeline(args)

