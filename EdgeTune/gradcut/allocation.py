"""
EdgeTune/gradcut/allocation.py

Module implementing Three-Tier Adapter Allocation.
Reference: EdgeTune Paper - Section 5 (Tiered Adapter Allocation).

Partitions candidate transformer weight matrices into three tiers based on net score S_l:
    1. Dedicated Adapter: High S_l (Independent LoRALinear)
    2. Shared Adapter: Moderate S_l (SharedLoRALinear)
    3. No Adapter: Low S_l (Frozen base nn.Linear)
"""

from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
from EdgeTune.lora.gated_lora import GatedLoRALinear
from EdgeTune.lora.ordinary_lora import LoRALinear
from EdgeTune.lora.shared_lora import SharedLoRALinear, SharedLoRAParameters


class AdapterTier(str, Enum):
    DEDICATED = "dedicated"
    SHARED = "shared"
    NONE = "none"


def extract_matrix_type(layer_id: str) -> str:
    """
    Extracts the matrix type suffix from layer identifier string.
    Examples:
        'model.layers.0.self_attn.q_proj' -> 'q_proj'
        'transformer.h.5.mlp.down_proj'   -> 'down_proj'
    """
    if "." in layer_id:
        return layer_id.rsplit(".", 1)[-1]
    return layer_id


def allocate_adapter_tiers(
    scores: Dict[str, float],
    importance_scores: Optional[Dict[str, float]] = None,
    p_dedicated: float = 0.2,
    p_shared: float = 0.5,
    k: float = 1.5,
    use_statistical_dedicated: bool = True,
) -> Dict[str, str]:
    r"""
    Partitions candidate transformer layers into three tiers: DEDICATED, SHARED, NONE.

    [PAPER] Section 5 (Tiered Adapter Allocation):
        1. Dedicated Adapter: Assigned to sensitivity outliers per matrix type t where:
               I_l > \mu_{I,t} + k * \sigma_{I,t}
           where k in [1.0, 2.0] (default: 1.5).
        2. Shared Adapter: Remaining active candidate layers with moderate net score S_l.
        3. None: Layers with low net score S_l (or pruned bottom tier).

    Args:
        scores: Dict mapping layer_id -> float net score S_l.
        importance_scores: Dict mapping layer_id -> float importance score I_l.
                           If provided and use_statistical_dedicated=True, used for DEDICATED selection.
        p_dedicated: Fallback proportion for Dedicated tier if statistical method is disabled or inapplicable.
        p_shared: Target proportion of layers assigned to Shared tier (default: 0.5 = 50%).
        k: Statistical multiplier for outlier detection (default: 1.5).
        use_statistical_dedicated: If True, uses I_l > \mu_I + k*\sigma_I per matrix type.

    Returns:
        Dict mapping layer_id -> tier string ('dedicated', 'shared', or 'none').
    """
    if not scores:
        raise ValueError("scores dictionary cannot be empty.")

    allocation: Dict[str, str] = {}
    candidate_keys = list(scores.keys())
    total_count = len(scores)

    # -------------------------------------------------------------------
    # Step 1: DEDICATED Tier Selection
    # -------------------------------------------------------------------
    dedicated_set: Set[str] = set()

    if use_statistical_dedicated and importance_scores is not None:
        # Group importance scores by matrix type (e.g., q_proj, v_proj)
        type_groups: Dict[str, List[Tuple[str, float]]] = {}
        for layer_id in candidate_keys:
            m_type = extract_matrix_type(layer_id)
            i_val = importance_scores.get(layer_id, 0.0)
            type_groups.setdefault(m_type, []).append((layer_id, i_val))

        # Check statistical outlier condition per matrix type t
        for m_type, items in type_groups.items():
            vals = [v for _, v in items]
            if len(vals) > 1:
                # Compute mean and standard deviation for matrix type t
                tensor_vals = torch.tensor(vals, dtype=torch.float32)
                mu_I = float(torch.mean(tensor_vals).item())
                sigma_I = float(torch.std(tensor_vals, unbiased=False).item())
                threshold = mu_I + (k * sigma_I)

                for layer_id, i_val in items:
                    if i_val > threshold:
                        dedicated_set.add(layer_id)
            elif len(vals) == 1:
                # Single layer fallback
                pass

    # Fallback to top p_dedicated proportion if no statistical dedicated found or disabled
    if not dedicated_set and p_dedicated > 0:
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        num_dedicated = max(1, int(round(total_count * p_dedicated)))
        for layer_id, _ in sorted_items[:num_dedicated]:
            dedicated_set.add(layer_id)

    # Assign DEDICATED status
    for layer_id in dedicated_set:
        allocation[layer_id] = AdapterTier.DEDICATED.value

    # -------------------------------------------------------------------
    # Step 2: SHARED and NONE Tier Selection for Remaining Layers
    # -------------------------------------------------------------------
    remaining_items = [
        (k_id, scores[k_id]) for k_id in candidate_keys if k_id not in dedicated_set
    ]
    # Sort remaining layers by net score S_l descending
    remaining_items.sort(key=lambda x: x[1], reverse=True)

    num_remaining = len(remaining_items)
    target_shared = int(round(total_count * p_shared)) if p_shared > 0 else 0
    num_shared = min(num_remaining, target_shared)

    for idx, (layer_id, _) in enumerate(remaining_items):
        if idx < num_shared:
            allocation[layer_id] = AdapterTier.SHARED.value
        else:
            allocation[layer_id] = AdapterTier.NONE.value

    return allocation


def apply_tier_allocation_to_model(
    model: nn.Module,
    allocation: Dict[str, str],
    r_dedicated: int = 8,
    r_shared: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    shared_params: Optional[SharedLoRAParameters] = None,
) -> Tuple[nn.Module, SharedLoRAParameters]:
    """
    Applies three-tier adapter allocation to model modules according to the allocation dictionary.
    
    Replaces candidate layers (or GatedLoRALinear probe layers) with:
        - LoRALinear for 'dedicated' tier
        - SharedLoRALinear for 'shared' tier
        - Base nn.Linear (frozen) for 'none' tier
        
    Returns:
        Tuple of (allocated_model, shared_params_container)
    """
    if shared_params is None:
        shared_params = SharedLoRAParameters(r=r_shared, lora_alpha=lora_alpha)

    for layer_id, tier in allocation.items():
        # Get module from model
        try:
            parent_name, target_name = layer_id.rsplit(".", 1) if "." in layer_id else ("", layer_id)
            parent = model.get_submodule(parent_name) if parent_name else model
            current_module = getattr(parent, target_name)
        except (AttributeError, ValueError):
            continue

        # Extract base nn.Linear if currently wrapped in GatedLoRALinear or other wrapper
        if isinstance(current_module, GatedLoRALinear):
            base_linear = current_module.base_layer
        elif isinstance(current_module, (LoRALinear, SharedLoRALinear)):
            base_linear = current_module.base_layer
        elif isinstance(current_module, nn.Linear):
            base_linear = current_module
        else:
            continue

        # Freeze base linear
        base_linear.weight.requires_grad = False
        if base_linear.bias is not None:
            base_linear.bias.requires_grad = False

        if tier == AdapterTier.DEDICATED.value:
            new_module = LoRALinear(
                base_layer=base_linear,
                r=r_dedicated,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
            )
            setattr(parent, target_name, new_module)
        elif tier == AdapterTier.SHARED.value:
            new_module = SharedLoRALinear(
                base_layer=base_linear,
                shared_params=shared_params,
                lora_dropout=lora_dropout,
            )
            setattr(parent, target_name, new_module)
        elif tier == AdapterTier.NONE.value:
            # Leave as raw frozen base linear layer
            setattr(parent, target_name, base_linear)

    return model, shared_params
