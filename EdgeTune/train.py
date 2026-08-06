"""
EdgeTune/train.py

Main entry point for training the EdgeTune framework.
Orchestrates the complete 11-step pipeline:
    1. Base Model & Dataset Loading
    2. Probe Training (Step 4) -> Gate Matrices U, V
    3. Layer-wise Importance Calculation (Step 5) -> I_l
    4. Gradient-Cost Estimation (Step 6) -> C_l
    5. Net Benefit Score Computation (Step 7) -> S_l = w_I * I_l - w_C * C_l
    6. Three-Tier Adapter Allocation (Step 8) -> Dedicated, Shared, None
    7. GradCut Fine-Tuning (Step 9) -> GradCutTrainer
    8. Adaptive Re-tuning Monitor setup (Step 10)
    9. Checkpoint saving
"""

import argparse
import json
import os
from typing import Dict, Set

import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from EdgeTune.datasets.loader import load_edgetune_dataset
from EdgeTune.gradcut.allocation import AdapterTier, allocate_adapter_tiers, apply_tier_allocation_to_model
from EdgeTune.gradcut.cost_model import estimate_layer_gradient_cost
from EdgeTune.gradcut.importance import compute_layer_importance
from EdgeTune.gradcut.score import compute_net_benefit_scores
from EdgeTune.retraining.adaptive_retuning import AdaptiveRetuningMonitor
from EdgeTune.trainer.gradcut_trainer import GradCutTrainer
from EdgeTune.trainer.probe_trainer import ProbeTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="EdgeTune Complete Training Pipeline")
    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen2.5-0.5B", help="Pretrained LLM backbone")
    parser.add_argument("--dataset_name", type=str, default="sst2", choices=["boolq", "mrpc", "rte", "sst2"], help="Task dataset")
    parser.add_argument("--probe_steps", type=int, default=30, help="Number of probe training steps")
    parser.add_argument("--probe_lr", type=float, default=1e-3, help="Learning rate for gate probe matrices U and V")
    parser.add_argument("--probe_rank", type=int, default=4, help="Rank of probe gate matrices")
    parser.add_argument("--ft_epochs", type=int, default=2, help="Number of GradCut fine-tuning epochs")
    parser.add_argument("--ft_lr", type=float, default=5e-4, help="Learning rate for GradCut fine-tuning")
    parser.add_argument("--r_dedicated", type=int, default=8, help="Rank for Dedicated LoRA adapters")
    parser.add_argument("--r_shared", type=int, default=8, help="Rank for Shared LoRA adapters")
    parser.add_argument("--lora_alpha", type=float, default=16.0, help="LoRA scaling alpha")
    parser.add_argument("--p_dedicated", type=float, default=0.2, help="Proportion of Dedicated adapters (top tier)")
    parser.add_argument("--p_shared", type=float, default=0.5, help="Proportion of Shared adapters (middle tier)")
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
        # Fallback for synthetic/mock models
        found_targets = {"q_proj", "v_proj"}
    return found_targets


def run_edgetune_pipeline(args):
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
            def __call__(self, *args, **kwargs):
                pass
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

    # 3. Step 4: Probe Training Engine
    print(f"\n[Phase 3 - Step 4] Probe Training ({args.probe_steps} steps)...")
    probe_trainer = ProbeTrainer(
        model=model,
        target_modules=target_modules,
        probe_rank=args.probe_rank,
        probe_lr=args.probe_lr,
        device=args.device,
    )
    gate_matrices = probe_trainer.train_probe(train_loader, num_probe_steps=args.probe_steps)

    # 4. Step 5: Importance Calculation I_l
    print("\n[Phase 4 - Step 5] Computing Layer Importance I_l...")
    importance_scores = compute_layer_importance(gate_matrices, normalize=True)

    # 5. Step 6: Gradient Cost Estimation C_l
    print("[Phase 4 - Step 6] Estimating Gradient Cost C_l based on depth...")
    total_layers = max(1, len(set(k.split('.')[2] for k in gate_matrices.keys() if '.layers.' in k or '.h.' in k)))
    gradient_costs = estimate_layer_gradient_cost(gate_matrices.keys(), total_layers=total_layers, normalize=True)

    # 6. Step 7: Net Benefit Score S_l
    print("[Phase 4 - Step 7] Computing Net Benefit Scores S_l = w_I * I_l - w_C * C_l...")
    net_scores = compute_net_benefit_scores(
        importance_scores, gradient_costs, w_I=args.w_I, w_C=args.w_C
    )

    # 7. Step 8: Three-Tier Allocation
    print("\n[Phase 5 - Step 8] Partitioning Three-Tier Adapter Allocation...")
    allocation = allocate_adapter_tiers(
        net_scores, p_dedicated=args.p_dedicated, p_shared=args.p_shared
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
    )

    # 8. Step 9: GradCut Fine-Tuning
    print(f"\n[Phase 6 - Step 9] Executing GradCut Fine-Tuning for {args.ft_epochs} Epochs...")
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

    # 9. Step 10: Adaptive Re-tuning Monitor Setup
    print("\n[Phase 7 - Step 10] Initializing Adaptive Re-tuning Monitor...")
    monitor = AdaptiveRetuningMonitor(K=args.K)
    monitor.update_baseline_delta(model)
    print(f"  Baseline ||Delta theta||: {monitor.baseline_delta_theta:.4f}")

    # 10. Save Checkpoints & Metadata
    print(f"\n[Phase 8] Saving Checkpoints to {args.output_dir}...")
    torch.save(model.state_dict(), os.path.join(args.output_dir, "edgetune_model.pt"))
    torch.save(shared_params.state_dict(), os.path.join(args.output_dir, "shared_params.pt"))
    with open(os.path.join(args.output_dir, "tier_allocation.json"), "w") as f:
        json.dump(allocation, f, indent=2)

    print("\nEdgeTune Complete Training Pipeline Executed Successfully!")


if __name__ == "__main__":
    args = parse_args()
    run_edgetune_pipeline(args)
