"""
EdgeTune/evaluate.py

Main entry point for evaluation across all baselines.
Reference: EdgeTune Paper - Evaluation Section.

Baselines:
    1. Full LoRA         - All target modules get dedicated LoRA adapters
    2. Shared Adapter    - All target modules share a single adapter pair
    3. No Adapter        - Frozen base model, no fine-tuning (zero-shot)
    4. GradCut           - EdgeTune tiered allocation with gradient cutting
    5. Random Allocation - Random assignment of Dedicated / Shared / None tiers
"""

import argparse
import copy
import json
import os
import random
from typing import Dict, Set

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from EdgeTune.datasets.loader import load_edgetune_dataset
from EdgeTune.gradcut.allocation import (
    AdapterTier,
    allocate_adapter_tiers,
    apply_tier_allocation_to_model,
)
from EdgeTune.gradcut.cost_model import estimate_layer_gradient_cost
from EdgeTune.gradcut.importance import compute_layer_importance
from EdgeTune.gradcut.score import compute_net_benefit_scores
from EdgeTune.lora.ordinary_lora import LoRALinear, inject_lora_into_model, mark_only_lora_as_trainable
from EdgeTune.lora.shared_lora import SharedLoRAParameters, inject_shared_lora_into_model
from EdgeTune.trainer.gradcut_trainer import GradCutTrainer
from EdgeTune.trainer.probe_trainer import ProbeTrainer
from EdgeTune.utils.metrics import evaluate_model


def parse_eval_args():
    parser = argparse.ArgumentParser(description="EdgeTune Evaluation Suite")
    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--dataset_name", type=str, default="sst2", choices=["boolq", "mrpc", "rte", "sst2"])
    parser.add_argument("--use_mock_model", action="store_true", help="Use mock model for testing")
    parser.add_argument("--probe_steps", type=int, default=30)
    parser.add_argument("--probe_rank", type=int, default=4)
    parser.add_argument("--probe_lr", type=float, default=1e-3)
    parser.add_argument("--ft_epochs", type=int, default=2)
    parser.add_argument("--ft_lr", type=float, default=5e-4)
    parser.add_argument("--r", type=int, default=8, help="LoRA rank for all methods")
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--p_dedicated", type=float, default=0.2)
    parser.add_argument("--p_shared", type=float, default=0.5)
    parser.add_argument("--w_I", type=float, default=1.0)
    parser.add_argument("--w_C", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_train_samples", type=int, default=64)
    parser.add_argument("--max_val_samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="c:/Users/Omkar Kadam/Desktop/MTp/EdgeTune/experiments/eval_output")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


# ========================================================================
#  Mock Model Factory (for offline testing without downloading LLMs)
# ========================================================================

class _MockBlock(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.q_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)

    def forward(self, x):
        return self.q_proj(x) + self.v_proj(x)


class MockLLM(nn.Module):
    def __init__(self, d=32, num_layers=4, num_labels=2):
        super().__init__()
        self.layers = nn.ModuleList([_MockBlock(d) for _ in range(num_layers)])
        self.classifier = nn.Linear(d, num_labels)
        self._d = d

    def forward(self, input_ids=None, labels=None, **kwargs):
        x = torch.randn(input_ids.size(0), input_ids.size(1), self._d, device=input_ids.device)
        for layer in self.layers:
            x = layer(x)
        logits = self.classifier(x.mean(dim=1))
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)
            return type("Output", (), {"loss": loss, "logits": logits})
        return type("Output", (), {"loss": None, "logits": logits})


class _DummyTokenizer:
    vocab_size = 1000
    pad_token = 0
    eos_token = 0
    def __call__(self, *args, **kwargs):
        pass


def create_model_and_tokenizer(args):
    """
    Creates model and tokenizer. Falls back to mock model if --use_mock_model or download fails.
    """
    if args.use_mock_model:
        return MockLLM(), _DummyTokenizer()

    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name_or_path, num_labels=2, trust_remote_code=True,
        )
        return model, tokenizer
    except Exception as e:
        print(f"Warning: Could not load '{args.model_name_or_path}' ({e}). Using MockLLM.")
        return MockLLM(), _DummyTokenizer()


def get_target_modules(model: nn.Module) -> Set[str]:
    target_names = {"q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    found = set()
    for name, mod in model.named_modules():
        for t in target_names:
            if name.endswith(t) and isinstance(mod, nn.Linear):
                found.add(t)
    return found if found else {"q_proj", "v_proj"}


# ========================================================================
#  Fine-Tuning Helper (used by all adapter-based baselines)
# ========================================================================

def finetune_model(
    model: nn.Module,
    train_loader: DataLoader,
    lr: float,
    epochs: int,
    device: str,
) -> nn.Module:
    """
    Generic fine-tuning loop over trainable parameters only.
    """
    model.to(device)
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        print("  Warning: no trainable parameters found, skipping fine-tuning.")
        return model
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    for epoch in range(1, epochs + 1):
        total_loss, n = 0.0, 0
        for batch in train_loader:
            if isinstance(batch, dict):
                input_ids = batch["input_ids"].to(device)
                labels = batch.get("labels", input_ids).to(device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            else:
                inputs, labels = batch[0].to(device), batch[1].to(device)
                outputs = model(inputs)
            if hasattr(outputs, "loss") and outputs.loss is not None:
                loss = outputs.loss
            else:
                logits = outputs.logits if hasattr(outputs, "logits") else outputs
                loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1
        avg = total_loss / max(1, n)
        print(f"    Epoch [{epoch}/{epochs}] Loss: {avg:.4f}")
    return model


# ========================================================================
#  Baseline 1: Full LoRA
# ========================================================================

def run_baseline_full_lora(
    base_model: nn.Module,
    target_modules: Set[str],
    train_loader: DataLoader,
    val_loader: DataLoader,
    args,
) -> Dict[str, float]:
    """
    Baseline 1: Standard LoRA applied to ALL target modules with dedicated adapters.
    """
    print("\n--- Baseline 1: Full LoRA ---")
    model = copy.deepcopy(base_model)
    inject_lora_into_model(model, target_modules, r=args.r, lora_alpha=args.lora_alpha)
    mark_only_lora_as_trainable(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: {trainable:,}")
    model = finetune_model(model, train_loader, lr=args.ft_lr, epochs=args.ft_epochs, device=args.device)
    results = evaluate_model(model, val_loader, device=args.device)
    results["trainable_params"] = trainable
    print(f"  Results: Acc={results['accuracy']:.4f}, F1={results['f1']:.4f}, Loss={results['loss']:.4f}")
    return results


# ========================================================================
#  Baseline 2: Shared Adapter
# ========================================================================

def run_baseline_shared_adapter(
    base_model: nn.Module,
    target_modules: Set[str],
    train_loader: DataLoader,
    val_loader: DataLoader,
    args,
) -> Dict[str, float]:
    """
    Baseline 2: All target modules share one (A_shared, B_shared) adapter pair.
    """
    print("\n--- Baseline 2: Shared Adapter ---")
    model = copy.deepcopy(base_model)
    model, shared_params = inject_shared_lora_into_model(
        model, target_modules, r=args.r, lora_alpha=args.lora_alpha,
    )
    # Freeze all then unfreeze shared params
    for p in model.parameters():
        p.requires_grad = False
    for p in shared_params.parameters():
        p.requires_grad = True

    trainable = sum(p.numel() for p in shared_params.parameters() if p.requires_grad)
    print(f"  Trainable params: {trainable:,}")
    model = finetune_model(model, train_loader, lr=args.ft_lr, epochs=args.ft_epochs, device=args.device)
    results = evaluate_model(model, val_loader, device=args.device)
    results["trainable_params"] = trainable
    print(f"  Results: Acc={results['accuracy']:.4f}, F1={results['f1']:.4f}, Loss={results['loss']:.4f}")
    return results


# ========================================================================
#  Baseline 3: No Adapter (Zero-Shot)
# ========================================================================

def run_baseline_no_adapter(
    base_model: nn.Module,
    val_loader: DataLoader,
    args,
) -> Dict[str, float]:
    """
    Baseline 3: Frozen base model, no fine-tuning, zero-shot evaluation.
    """
    print("\n--- Baseline 3: No Adapter (Zero-Shot) ---")
    model = copy.deepcopy(base_model)
    for p in model.parameters():
        p.requires_grad = False
    results = evaluate_model(model, val_loader, device=args.device)
    results["trainable_params"] = 0
    print(f"  Results: Acc={results['accuracy']:.4f}, F1={results['f1']:.4f}, Loss={results['loss']:.4f}")
    return results


# ========================================================================
#  Baseline 4: GradCut (EdgeTune)
# ========================================================================

def run_baseline_gradcut(
    base_model: nn.Module,
    target_modules: Set[str],
    train_loader: DataLoader,
    val_loader: DataLoader,
    args,
) -> Dict[str, float]:
    """
    Baseline 4: Full EdgeTune GradCut pipeline.
    Probe -> I_l -> C_l -> S_l -> Tiered Allocation -> GradCut Fine-Tuning.
    """
    print("\n--- Baseline 4: GradCut (EdgeTune) ---")
    model = copy.deepcopy(base_model)

    # Phase A: Probe Training
    print("  [Probe Phase]")
    probe_trainer = ProbeTrainer(
        model=model,
        target_modules=target_modules,
        probe_rank=args.probe_rank,
        probe_lr=args.probe_lr,
        device=args.device,
    )
    gate_matrices = probe_trainer.train_probe(train_loader, num_probe_steps=args.probe_steps)

    # Phase B: Importance, Cost, Score
    importance_scores = compute_layer_importance(gate_matrices, normalize=True)
    total_layers = max(1, len(set(
        k.split('.')[2] for k in gate_matrices.keys()
        if '.layers.' in k or '.h.' in k
    )))
    gradient_costs = estimate_layer_gradient_cost(gate_matrices.keys(), total_layers=total_layers, normalize=True)
    net_scores = compute_net_benefit_scores(importance_scores, gradient_costs, w_I=args.w_I, w_C=args.w_C)

    # Phase C: Three-Tier Allocation
    allocation = allocate_adapter_tiers(net_scores, p_dedicated=args.p_dedicated, p_shared=args.p_shared)
    ded = sum(1 for v in allocation.values() if v == AdapterTier.DEDICATED.value)
    sha = sum(1 for v in allocation.values() if v == AdapterTier.SHARED.value)
    non = sum(1 for v in allocation.values() if v == AdapterTier.NONE.value)
    print(f"  Allocation: {ded} Dedicated, {sha} Shared, {non} None.")

    model, shared_params = apply_tier_allocation_to_model(
        model=probe_trainer.model,
        allocation=allocation,
        r_dedicated=args.r,
        r_shared=args.r,
        lora_alpha=args.lora_alpha,
    )

    # Phase D: GradCut Fine-Tuning
    print("  [GradCut Fine-Tuning]")
    gradcut_trainer = GradCutTrainer(
        model=model,
        shared_params=shared_params,
        allocation=allocation,
        lr=args.ft_lr,
        device=args.device,
    )
    for epoch in range(1, args.ft_epochs + 1):
        epoch_loss = gradcut_trainer.train_epoch(train_loader)
        print(f"    Epoch [{epoch}/{args.ft_epochs}] Loss: {epoch_loss:.4f}")
    gradcut_trainer.remove_hooks()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable += sum(p.numel() for p in shared_params.parameters() if p.requires_grad)
    results = evaluate_model(model, val_loader, device=args.device)
    results["trainable_params"] = trainable
    print(f"  Results: Acc={results['accuracy']:.4f}, F1={results['f1']:.4f}, Loss={results['loss']:.4f}")
    return results


# ========================================================================
#  Baseline 5: Random Adapter Allocation
# ========================================================================

def run_baseline_random_allocation(
    base_model: nn.Module,
    target_modules: Set[str],
    train_loader: DataLoader,
    val_loader: DataLoader,
    args,
) -> Dict[str, float]:
    """
    Baseline 5: Random assignment of Dedicated / Shared / None tiers (no probe).
    """
    print("\n--- Baseline 5: Random Adapter Allocation ---")
    model = copy.deepcopy(base_model)

    # Identify all candidate linear layers matching target_modules
    candidate_keys = []
    for name, mod in model.named_modules():
        if any(name.endswith(t) for t in target_modules) and isinstance(mod, nn.Linear):
            candidate_keys.append(name)

    rng = random.Random(args.seed)
    tiers = [AdapterTier.DEDICATED.value, AdapterTier.SHARED.value, AdapterTier.NONE.value]
    allocation = {k: rng.choice(tiers) for k in candidate_keys}

    ded = sum(1 for v in allocation.values() if v == AdapterTier.DEDICATED.value)
    sha = sum(1 for v in allocation.values() if v == AdapterTier.SHARED.value)
    non = sum(1 for v in allocation.values() if v == AdapterTier.NONE.value)
    print(f"  Random Allocation: {ded} Dedicated, {sha} Shared, {non} None.")

    model, shared_params = apply_tier_allocation_to_model(
        model=model,
        allocation=allocation,
        r_dedicated=args.r,
        r_shared=args.r,
        lora_alpha=args.lora_alpha,
    )

    # Fine-tune only adapted parameters
    for p in model.parameters():
        if "lora_" not in getattr(p, "_name", ""):
            pass  # keep requires_grad as set by allocation

    model = finetune_model(model, train_loader, lr=args.ft_lr, epochs=args.ft_epochs, device=args.device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable += sum(p.numel() for p in shared_params.parameters() if p.requires_grad)
    results = evaluate_model(model, val_loader, device=args.device)
    results["trainable_params"] = trainable
    print(f"  Results: Acc={results['accuracy']:.4f}, F1={results['f1']:.4f}, Loss={results['loss']:.4f}")
    return results


# ========================================================================
#  Main Evaluation Runner
# ========================================================================

def run_evaluation(args):
    print("=" * 70)
    print(f"  EdgeTune Evaluation Suite | Dataset: {args.dataset_name.upper()}")
    print("=" * 70)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model and dataset
    base_model, tokenizer = create_model_and_tokenizer(args)
    target_modules = get_target_modules(base_model)
    print(f"Target modules: {target_modules}")

    train_loader, val_loader = load_edgetune_dataset(
        dataset_name=args.dataset_name,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )

    # Run all 5 baselines
    all_results: Dict[str, Dict[str, float]] = {}

    all_results["1_full_lora"] = run_baseline_full_lora(
        base_model, target_modules, train_loader, val_loader, args,
    )
    all_results["2_shared_adapter"] = run_baseline_shared_adapter(
        base_model, target_modules, train_loader, val_loader, args,
    )
    all_results["3_no_adapter"] = run_baseline_no_adapter(
        base_model, val_loader, args,
    )
    all_results["4_gradcut_edgetune"] = run_baseline_gradcut(
        base_model, target_modules, train_loader, val_loader, args,
    )
    all_results["5_random_allocation"] = run_baseline_random_allocation(
        base_model, target_modules, train_loader, val_loader, args,
    )

    # Print summary table
    print("\n" + "=" * 70)
    print(f"{'Baseline':<30} {'Accuracy':>10} {'F1':>10} {'Loss':>10} {'Params':>12}")
    print("-" * 70)
    for name, res in all_results.items():
        print(f"{name:<30} {res['accuracy']:>10.4f} {res['f1']:>10.4f} {res['loss']:>10.4f} {res['trainable_params']:>12,}")
    print("=" * 70)

    # Save results
    results_path = os.path.join(args.output_dir, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    args = parse_eval_args()
    run_evaluation(args)
