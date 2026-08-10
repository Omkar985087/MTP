"""
EdgeTune/gradcut/importance.py

Module implementing Layer-wise Importance calculation.
Reference: EdgeTune Paper - Section 4.

[PAPER] Section 4 formulation:
    I_l = ||u_l||_F + ||v_l||_F
where u_l in R^{d_out} and v_l in R^{r} are the trained per-layer diagonal gate vectors.

Note: For a vector u, ||u||_F = ||u||_2 = sqrt(sum(u_i^2)).
This is mathematically identical to ||diag(u)||_F.
"""

from typing import Dict, Tuple

import torch


def compute_layer_importance(
    gate_matrices: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    normalize: bool = True,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """
    Computes the importance score I_l for each layer weight matrix from trained gate vectors (u_l, v_l).
    
    Formula:
        I_l^{raw} = ||u_l||_2 + ||v_l||_2
        
    Args:
        gate_matrices: Mapping of layer_id -> (u_l, v_l) PyTorch 1D gate vector tensors.
        normalize: If True, min-max normalizes scores to [0, 1] range across all layers.
        eps: Small constant for numerical stability.
        
    Returns:
        Dictionary mapping layer_id -> float importance score I_l.
    """
    if not gate_matrices:
        raise ValueError("gate_matrices dictionary cannot be empty.")

    raw_scores: Dict[str, float] = {}

    for layer_id, (u_tensor, v_tensor) in gate_matrices.items():
        # [PAPER] Compute L2 norm (vector Frobenius norm) for gate vectors u_l and v_l
        norm_u = torch.linalg.norm(u_tensor.detach().flatten(), ord=2).item()
        norm_v = torch.linalg.norm(v_tensor.detach().flatten(), ord=2).item()
        raw_scores[layer_id] = norm_u + norm_v

    if not normalize:
        return raw_scores

    # Min-Max Normalization to [0, 1] range across all candidate layers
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

