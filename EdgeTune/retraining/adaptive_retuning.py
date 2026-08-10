r"""
EdgeTune/retraining/adaptive_retuning.py

Module implementing Adaptive Re-tuning & Shift Detection.
Reference: EdgeTune Paper - Section 6 (Adaptive Re-tuning Engine).

[PAPER] Section 6 formulation:
    Model drift norm between model releases t and t-1:
        ||R_t||_F = ||\theta_t - \theta_{t-1}||_F

    Re-tuning condition threshold:
        ||R_t||_F > K * ||\Delta \theta_{t-1}||_F

    where:
        \theta_t       -- Base model parameters of new release t
        \theta_{t-1}   -- Base model parameters of previous release t-1
        \Delta \theta  -- Personalization patch (LoRA adapter parameter weights)
        K              -- Multiplicative threshold factor (calibrated per model family, default: 1.5)

If drift exceeds threshold, probe phase and adapter tier reallocation are triggered;
otherwise existing personalization patch \Delta \theta is reused without re-tuning.
"""

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from EdgeTune.lora.shared_lora import SharedLoRAParameters


def compute_tensor_l2_norm(tensors: Union[torch.Tensor, List[torch.Tensor]]) -> float:
    """
    Computes global Frobenius / L2 norm of a single tensor or list of tensors.
    """
    if isinstance(tensors, torch.Tensor):
        return torch.linalg.norm(tensors.detach().flatten(), ord=2).item()
    
    total_sq = 0.0
    for t in tensors:
        flat = t.detach().flatten()
        total_sq += torch.sum(flat * flat).item()
    return float(torch.sqrt(torch.tensor(total_sq)).item())


def compute_adapter_patch_norm(
    model: nn.Module,
    shared_params: Optional[SharedLoRAParameters] = None,
) -> float:
    r"""
    Computes the Frobenius norm of the personalization adapter patch ||\Delta \theta||_F.
    
    [PAPER] Section 6: Collects parameters from Dedicated LoRA layers and Shared LoRA layers.
    """
    adapter_tensors: List[torch.Tensor] = []
    
    # Collect dedicated LoRA parameters and probe gate parameters
    for name, param in model.named_parameters():
        if param.requires_grad or "lora_" in name or "shared_" in name or "gate_" in name:
            adapter_tensors.append(param.detach())
            
    # Collect shared adapter parameters if container provided
    if shared_params is not None:
        for param in shared_params.parameters():
            if not any(param is p for p in adapter_tensors):
                adapter_tensors.append(param.detach())
                
    if not adapter_tensors:
        return 1.0
        
    return compute_tensor_l2_norm(adapter_tensors)


def compute_parameter_residual_shift(
    theta_t: Union[torch.Tensor, List[torch.Tensor], Dict[str, torch.Tensor], nn.Module],
    theta_prev: Union[torch.Tensor, List[torch.Tensor], Dict[str, torch.Tensor], nn.Module],
) -> float:
    """
    Computes model drift norm: ||R_t||_F = ||\theta_t - \theta_{t-1}||_F
    
    Args:
        theta_t: Current base model parameters (Tensor, List of Tensors, State Dict, or nn.Module).
        theta_prev: Previous base model parameters (same type as theta_t).
        
    Returns:
        float Frobenius norm of the residual shift ||R_t||_F.
    """
    # Case 1: PyTorch nn.Module objects
    if isinstance(theta_t, nn.Module) and isinstance(theta_prev, nn.Module):
        dict_t = theta_t.state_dict()
        dict_prev = theta_prev.state_dict()
        return compute_parameter_residual_shift(dict_t, dict_prev)

    # Case 2: State Dictionaries mapping param_name -> Tensor
    if isinstance(theta_t, dict) and isinstance(theta_prev, dict):
        diffs = []
        for name, tensor_t in theta_t.items():
            if name in theta_prev and "lora_" not in name and "gate_" not in name:
                tensor_prev = theta_prev[name]
                if tensor_t.shape == tensor_prev.shape:
                    diffs.append(tensor_t.detach() - tensor_prev.detach())
        if not diffs:
            return 0.0
        return compute_tensor_l2_norm(diffs)

    # Case 3: Single Tensor inputs
    if isinstance(theta_t, torch.Tensor) and isinstance(theta_prev, torch.Tensor):
        diff = theta_t.detach() - theta_prev.detach()
        return compute_tensor_l2_norm(diff)
    
    # Case 4: List of Tensors
    if isinstance(theta_t, list) and isinstance(theta_prev, list):
        if len(theta_t) != len(theta_prev):
            raise ValueError(f"Mismatch in list lengths: {len(theta_t)} vs {len(theta_prev)}")
        diffs = [(t1.detach() - t2.detach()) for t1, t2 in zip(theta_t, theta_prev)]
        return compute_tensor_l2_norm(diffs)

    raise TypeError("theta_t and theta_prev types must match (Tensor, List[Tensor], StateDict, or nn.Module)")


def evaluate_reuse_threshold(
    residual_shift_norm: float,
    delta_theta_norm: float,
    K: float = 1.5,
) -> bool:
    r"""
    Evaluates re-tuning condition threshold:
        ||\Delta \theta||_F > K * ||\Delta \theta||_F
        
    Args:
        residual_shift_norm: ||R_t||_F base model parameter drift norm.
        delta_theta_norm: ||\Delta \theta||_F baseline adapter patch norm.
        K: Multiplicative threshold factor (default: 1.5).
        
    Returns:
        True if re-tuning should be triggered, False if existing adapter patch can be reused.
    """
    if delta_theta_norm <= 0:
        return True
    return residual_shift_norm > (K * delta_theta_norm)


class AdaptiveRetuningMonitor:
    """
    Stateful monitor that tracks base model parameter drift across release steps t.
    """

    def __init__(self, K: float = 1.5, default_delta_theta: float = 1.0):
        self.K = K
        self.default_delta_theta = default_delta_theta
        self.prev_theta_state: Optional[Dict[str, torch.Tensor]] = None
        self.prev_theta: Optional[torch.Tensor] = None
        self.baseline_delta_theta: float = default_delta_theta
        self.step_history: List[Dict[str, float]] = []

    def update_baseline_delta(
        self,
        adapter_model: nn.Module,
        shared_params: Optional[SharedLoRAParameters] = None,
    ):
        r"""
        Calculates norm of current personalization patch ||\Delta \theta||_F.
        """
        patch_norm = compute_adapter_patch_norm(adapter_model, shared_params)
        self.baseline_delta_theta = max(1e-6, patch_norm)

    def evaluate_model_release_drift(
        self,
        new_model: nn.Module,
        shared_params: Optional[SharedLoRAParameters] = None,
    ) -> Tuple[bool, float, float]:
        """
        Evaluates drift between new cloud model release t and previous release t-1.
        
        Args:
            new_model: New base LLM release instance or state dict.
            shared_params: Optional shared adapter parameter container.
            
        Returns:
            Tuple of (should_retune: bool, R_t_norm: float, threshold: float)
        """
        current_state = new_model.state_dict() if isinstance(new_model, nn.Module) else new_model

        if self.prev_theta_state is None:
            # First release: save state dict as baseline, return no retune needed
            self.prev_theta_state = {k: v.detach().clone() for k, v in current_state.items()}
            return False, 0.0, self.K * self.baseline_delta_theta

        # Compute base model parameter drift ||R_t||_F
        r_t_norm = compute_parameter_residual_shift(current_state, self.prev_theta_state)
        threshold = self.K * self.baseline_delta_theta
        should_retune = r_t_norm > threshold

        self.step_history.append({
            "R_t_norm": r_t_norm,
            "delta_theta_norm": self.baseline_delta_theta,
            "threshold": threshold,
            "triggered": float(should_retune),
        })

        # Update previous release baseline
        self.prev_theta_state = {k: v.detach().clone() for k, v in current_state.items()}

        return should_retune, r_t_norm, threshold

    def check_trigger_retuning(
        self,
        current_theta: Union[torch.Tensor, nn.Module, Dict[str, torch.Tensor]],
        model: Optional[nn.Module] = None,
    ) -> Tuple[bool, float]:
        """
        Checks whether current state or representation vector triggers re-tuning at step t.
        Maintained for backward compatibility.
        """
        if model is not None:
            self.update_baseline_delta(model)

        if isinstance(current_theta, (nn.Module, dict)):
            should_retune, r_t_norm, _ = self.evaluate_model_release_drift(current_theta)
            return should_retune, r_t_norm

        if self.prev_theta is None:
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

        self.prev_theta = current_theta.detach().clone()

        return should_retune, r_t_norm
