"""
EdgeTune/gradcut/cost_model.py

Module implementing Gradient-Cost Estimation C_l based on layer depth.
Reference: EdgeTune Paper - Section 4 & 5.
In backward pass, updating a layer at depth l requires propagating gradients through 
all layers from (L-1) down to l. Thus earlier/shallower layers incur higher backpropagation cost.

Formulation:
    C_l = (total_layers - l) / total_layers
where l is the 0-indexed layer depth and total_layers is the model depth L.
"""

import re
from typing import Dict, Iterable, List, Union


def extract_layer_index(layer_key: str) -> int:
    """
    Extracts 0-indexed layer integer index from layer key string.
    Examples:
        'model.layers.5.self_attn.q_proj' -> 5
        'transformer.h.12.mlp.down_proj' -> 12
    """
    match = re.search(r'\.(?:layers|h)\.(\d+)\.', layer_key)
    if match:
        return int(match.group(1))
    
    # Fallback search for any isolated digit sequence if pattern differs
    match_fallback = re.search(r'(\d+)', layer_key)
    if match_fallback:
        return int(match_fallback.group(1))
    
    return 0


def estimate_layer_gradient_cost(
    layer_keys: Iterable[str],
    total_layers: int,
    normalize: bool = True,
) -> Dict[str, float]:
    """
    Estimates gradient computation and memory cost C_l for each layer key based on depth.
    
    Args:
        layer_keys: Collection of layer identifier strings.
        total_layers: Total number of transformer layers in model (L).
        normalize: If True, min-max normalizes cost values to [0, 1] range.
        
    Returns:
        Dictionary mapping layer_id -> float cost C_l.
    """
    if total_layers <= 0:
        raise ValueError(f"total_layers must be > 0, got {total_layers}")

    raw_costs: Dict[str, float] = {}

    for key in layer_keys:
        l_idx = extract_layer_index(key)
        # Cost is proportional to number of layers backpropagated through: (L - l) / L
        cost = (total_layers - l_idx) / float(total_layers)
        raw_costs[key] = cost

    if not normalize or len(raw_costs) <= 1:
        return raw_costs

    # Min-max normalization across provided layers
    min_val = min(raw_costs.values())
    max_val = max(raw_costs.values())
    denom = max_val - min_val

    normalized_costs: Dict[str, float] = {}
    for key, cost_val in raw_costs.items():
        if denom > 1e-8:
            norm_cost = (cost_val - min_val) / denom
        else:
            norm_cost = cost_val
        normalized_costs[key] = float(norm_cost)

    return normalized_costs
