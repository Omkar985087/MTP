"""
EdgeTune/gradcut/importance.py

Module implementing Layer-wise Importance calculation.
Reference: EdgeTune Paper - Section 4.
Computes the parameter sensitivity metric I_l for every candidate transformer weight matrix l:
    I_l = ||u_l||_F + ||v_l||_F
where ||.||_F denotes the Frobenius norm of the probe-trained gate matrices U_l and V_l.
"""

from typing import Dict, Tuple

import torch


def compute_layer_importance(
    gate_matrices: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    normalize: bool = True,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """
    Computes the importance score I_l for each layer weight matrix from trained gate tensors (U_l, V_l).
    
    Formula:
        I_l^{raw} = ||U_l||_F + ||V_l||_F
        
    Args:
        gate_matrices: Mapping of layer_id -> (U_l, V_l) PyTorch tensors.
        normalize: If True, min-max normalizes scores to [0, 1] range across all layers.
        eps: Small constant for numerical stability.
        
    Returns:
        Dictionary mapping layer_id -> float importance score I_l.
    """
    if not gate_matrices:
        raise ValueError("gate_matrices dictionary cannot be empty.")

    raw_scores: Dict[str, float] = {}

    for layer_id, (u_tensor, v_tensor) in gate_matrices.items():
        norm_u = torch.linalg.norm(u_tensor, ord='fro').item()
        norm_v = torch.linalg.norm(v_tensor, ord='fro').item()
        raw_scores[layer_id] = norm_u + norm_v

    if not normalize:
        return raw_scores

    # Min-Max Normalization to [0, 1] range
    min_val = min(raw_scores.values())
    max_val = max(raw_scores.values())
    denom = max_val - min_val

    normalized_scores: Dict[str, float] = {}
    for layer_id, raw_val in raw_scores.items():
        if denom > eps:
            norm_score = (raw_val - min_val) / (denom + eps)
        else:
            norm_score = 1.0  # Equal score if all values are identical
        normalized_scores[layer_id] = float(norm_score)

    return normalized_scores
