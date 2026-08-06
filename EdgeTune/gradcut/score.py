"""
EdgeTune/gradcut/score.py

Module implementing Net Benefit Score S_l computation.
Reference: EdgeTune Paper - Section 4 & 5.
Combines layer-wise importance metric I_l and gradient-cost estimation C_l:
    S_l = w_I * I_l - w_C * C_l
where w_I >= 0 and w_C >= 0 are weighting hyperparameters.
Higher scores S_l prioritize layers with high task sensitivity and low backward pass cost.
"""

from typing import Dict


def compute_net_benefit_scores(
    importance_scores: Dict[str, float],
    gradient_costs: Dict[str, float],
    w_I: float = 1.0,
    w_C: float = 0.5,
) -> Dict[str, float]:
    """
    Computes the net benefit score S_l for each layer weight matrix.
    
    Formula:
        S_l = w_I * I_l - w_C * C_l
        
    Args:
        importance_scores: Dict mapping layer_id -> normalized importance score I_l.
        gradient_costs: Dict mapping layer_id -> normalized cost score C_l.
        w_I: Weight hyperparameter for importance term (default: 1.0).
        w_C: Weight hyperparameter for cost penalty term (default: 0.5).
        
    Returns:
        Dict mapping layer_id -> float net benefit score S_l.
    """
    if not importance_scores or not gradient_costs:
        raise ValueError("importance_scores and gradient_costs dictionaries cannot be empty.")

    net_scores: Dict[str, float] = {}

    for layer_id, i_val in importance_scores.items():
        if layer_id not in gradient_costs:
            raise KeyError(f"Layer ID '{layer_id}' found in importance_scores but missing from gradient_costs.")
        c_val = gradient_costs[layer_id]
        
        s_val = (w_I * float(i_val)) - (w_C * float(c_val))
        net_scores[layer_id] = float(s_val)

    return net_scores
