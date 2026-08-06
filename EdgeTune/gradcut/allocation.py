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


def allocate_adapter_tiers(
    scores: Dict[str, float],
    p_dedicated: float = 0.2,
    p_shared: float = 0.5,
) -> Dict[str, str]:
    """
    Sorts layers by net score S_l descending and partitions them into three tiers.
    
    Args:
        scores: Dict mapping layer_id -> float score S_l.
        p_dedicated: Proportion of total layers assigned to Dedicated tier (e.g. 0.2 = top 20%).
        p_shared: Proportion of total layers assigned to Shared tier (e.g. 0.5 = next 50%).
        
    Returns:
        Dict mapping layer_id -> tier string ('dedicated', 'shared', or 'none').
    """
    if not scores:
        raise ValueError("scores dictionary cannot be empty.")

    total_count = len(scores)
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    num_dedicated = max(1, int(round(total_count * p_dedicated))) if p_dedicated > 0 else 0
    num_shared = int(round(total_count * p_shared)) if p_shared > 0 else 0

    # Ensure total allocated does not exceed count
    if num_dedicated + num_shared > total_count:
        num_shared = total_count - num_dedicated

    allocation: Dict[str, str] = {}
    for idx, (layer_id, score) in enumerate(sorted_items):
        if idx < num_dedicated:
            allocation[layer_id] = AdapterTier.DEDICATED.value
        elif idx < num_dedicated + num_shared:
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
