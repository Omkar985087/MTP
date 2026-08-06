"""
EdgeTune/retraining/adaptive_retuning.py

Module implementing Adaptive Re-tuning & Shift Detection.
Reference: EdgeTune Paper - Section 6 (Adaptive Re-tuning Engine).

Computes parameter / feature representation drift norm:
    R_t = ||\theta_t - \theta_{t-1}||_2

Evaluates reuse condition threshold:
    ||R_t||_2 > K * ||\Delta \theta||_2

Triggers probe phase and adapter tier reallocation if shift exceeds threshold K,
otherwise reuses existing adapter allocation to minimize on-device re-tuning overhead.
"""

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn


def compute_tensor_l2_norm(tensors: Union[torch.Tensor, List[torch.Tensor]]) -> float:
    """
    Computes global L2 norm of a single tensor or list of tensors.
    """
    if isinstance(tensors, torch.Tensor):
        return torch.linalg.norm(tensors.detach().flatten(), ord=2).item()
    
    total_sq = 0.0
    for t in tensors:
        flat = t.detach().flatten()
        total_sq += torch.sum(flat * flat).item()
    return float(torch.sqrt(torch.tensor(total_sq)).item())


def compute_parameter_residual_shift(
    theta_t: Union[torch.Tensor, List[torch.Tensor]],
    theta_prev: Union[torch.Tensor, List[torch.Tensor]],
) -> float:
    """
    Computes residual shift norm: R_t = ||\theta_t - \theta_{t-1}||_2
    
    Args:
        theta_t: Current parameter/feature vector(s) at time t.
        theta_prev: Previous parameter/feature vector(s) at time t-1.
        
    Returns:
        float L2 norm of the residual shift ||R_t||_2.
    """
    if isinstance(theta_t, torch.Tensor) and isinstance(theta_prev, torch.Tensor):
        diff = theta_t.detach() - theta_prev.detach()
        return compute_tensor_l2_norm(diff)
    
    if isinstance(theta_t, list) and isinstance(theta_prev, list):
        if len(theta_t) != len(theta_prev):
            raise ValueError(f"Mismatch in list lengths: {len(theta_t)} vs {len(theta_prev)}")
        diffs = [(t1.detach() - t2.detach()) for t1, t2 in zip(theta_t, theta_prev)]
        return compute_tensor_l2_norm(diffs)

    raise TypeError("theta_t and theta_prev must be both torch.Tensor or both List[torch.Tensor]")


def evaluate_reuse_threshold(
    residual_shift_norm: float,
    delta_theta_norm: float,
    K: float = 1.5,
) -> bool:
    """
    Evaluates re-tuning condition threshold:
        ||R_t||_2 > K * ||\Delta \theta||_2
        
    Args:
        residual_shift_norm: ||R_t||_2.
        delta_theta_norm: ||\Delta \theta||_2 baseline adapter perturbation.
        K: Multiplicative threshold factor (default: 1.5).
        
    Returns:
        True if re-tuning should be triggered, False if existing adapter can be reused.
    """
    if delta_theta_norm <= 0:
        return True
    return residual_shift_norm > (K * delta_theta_norm)


class AdaptiveRetuningMonitor:
    """
    Stateful monitor that tracks task distribution shifts across time steps t.
    """

    def __init__(self, K: float = 1.5, default_delta_theta: float = 1.0):
        self.K = K
        self.default_delta_theta = default_delta_theta
        self.prev_theta: Optional[torch.Tensor] = None
        self.baseline_delta_theta: float = default_delta_theta
        self.step_history: List[Dict[str, float]] = []

    def update_baseline_delta(self, adapter_model: nn.Module):
        """
        Calculates norm of current adapter weights ||\Delta \theta||_2.
        """
        adapter_params = [
            p.detach() for n, p in adapter_model.named_parameters()
            if p.requires_grad and ("lora_" in n or "shared_" in n)
        ]
        if adapter_params:
            self.baseline_delta_theta = max(1e-6, compute_tensor_l2_norm(adapter_params))
        else:
            self.baseline_delta_theta = self.default_delta_theta

    def check_trigger_retuning(
        self,
        current_theta: torch.Tensor,
        model: Optional[nn.Module] = None,
    ) -> Tuple[bool, float]:
        """
        Checks whether current task representation vector triggers re-tuning at step t.
        
        Args:
            current_theta: Representation/embedding tensor for time step t.
            model: Optional model to update baseline ||\Delta \theta||_2.
            
        Returns:
            Tuple of (should_retune: bool, R_t_norm: float)
        """
        if model is not None:
            self.update_baseline_delta(model)

        if self.prev_theta is None:
            # First step: initialize prev_theta and do not trigger retune
            self.prev_theta = current_theta.detach().clone()
            return False, 0.0

        r_t_norm = compute_parameter_residual_shift(current_theta, self.prev_theta)
        should_retune = evaluate_reuse_threshold(r_t_norm, self.baseline_delta_theta, K=self.K)

        self.step_history.append({
            "R_t_norm": r_t_norm,
            "delta_theta_norm": self.baseline_delta_theta,
            "threshold": self.K * self.baseline_delta_theta,
            "triggered": float(should_retune),
        })

        # Update previous theta state
        self.prev_theta = current_theta.detach().clone()

        return should_retune, r_t_norm
