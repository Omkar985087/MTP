"""
EdgeTune/lora/gated_lora.py

Module implementing Gate matrices U and V for probe training.
Reference: EdgeTune Paper - Section 3 & 4.
For every transformer matrix W_l, probe gate matrices U_l \in R^{d_{out} \times r} and V_l \in R^{r \times d_{in}}
are introduced to evaluate parameter sensitivity during probe fine-tuning.
"""

import math
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn


class GatedLoRALinear(nn.Module):
    """
    Gated / Probe Linear layer containing gate matrices U and V.
    
    Mathematical Formulation:
        y = W_0 x + U_l V_l x
        where W_0 is the frozen base linear layer,
        U_l \in \mathbb{R}^{d_{out} \times r_p} = 0 at initialization,
        V_l \in \mathbb{R}^{r_p \times d_{in}} ~ N(0, 1/r_p) or Kaiming uniform.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        probe_rank: int = 8,
        scaling: float = 1.0,
        layer_id: Optional[str] = None,
    ):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"base_layer must be nn.Linear, got {type(base_layer)}")

        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.probe_rank = probe_rank
        self.scaling = scaling
        self.layer_id = layer_id or "unnamed_layer"

        # Freeze base layer weight and bias
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        # Gate matrices U and V
        self.gate_V = nn.Parameter(torch.zeros(probe_rank, self.in_features))
        self.gate_U = nn.Parameter(torch.zeros(self.out_features, probe_rank))
        self.reset_parameters()

        # Flag to enable/disable probe perturbation forward pass
        self.probe_enabled = True

    def reset_parameters(self):
        """
        Initialize gate matrices:
        V ~ Kaiming Uniform
        U = 0
        Guaranteeing U * V = 0 at probe initialization.
        """
        nn.init.kaiming_uniform_(self.gate_V, a=math.sqrt(5))
        nn.init.zeros_(self.gate_U)

    def get_frobenius_norms(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns Frobenius norm of U and V:
            ||U||_F, ||V||_F
        """
        norm_u = torch.linalg.norm(self.gate_U, ord='fro')
        norm_v = torch.linalg.norm(self.gate_V, ord='fro')
        return norm_u, norm_v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: y = W_0(x) + scaling * U * V * x
        """
        base_out = self.base_layer(x)
        if self.probe_enabled and self.probe_rank > 0:
            gate_out = (x @ self.gate_V.transpose(0, 1)) @ self.gate_U.transpose(0, 1)
            return base_out + gate_out * self.scaling
        return base_out

    def extra_repr(self) -> str:
        return (
            f"layer_id={self.layer_id}, in_features={self.in_features}, "
            f"out_features={self.out_features}, probe_rank={self.probe_rank}"
        )


def inject_gate_matrices_into_model(
    model: nn.Module,
    target_modules: Set[str],
    probe_rank: int = 8,
    scaling: float = 1.0,
) -> Tuple[nn.Module, Dict[str, GatedLoRALinear]]:
    """
    Replaces target linear layers in model with GatedLoRALinear containing probe matrices U and V.
    
    Args:
        model: Backbone transformer model.
        target_modules: Module name suffixes to inject gate matrices into.
        probe_rank: Rank of probe matrices U and V.
        scaling: Output scaling factor.
        
    Returns:
        Tuple of (model_with_gates, dict_mapping_module_name_to_gated_layer)
    """
    gated_modules: Dict[str, GatedLoRALinear] = {}
    key_list = [key for key, _ in model.named_modules()]

    for key in key_list:
        target_module_found = any(key.endswith(target_name) for target_name in target_modules)
        if target_module_found:
            parent_name, target_name = key.rsplit(".", 1) if "." in key else ("", key)
            parent = model.get_submodule(parent_name) if parent_name else model
            target_module = getattr(parent, target_name)

            if isinstance(target_module, nn.Linear) and not isinstance(target_module, GatedLoRALinear):
                new_module = GatedLoRALinear(
                    base_layer=target_module,
                    probe_rank=probe_rank,
                    scaling=scaling,
                    layer_id=key,
                )
                setattr(parent, target_name, new_module)
                gated_modules[key] = new_module

    return model, gated_modules


def mark_only_gates_as_trainable(model: nn.Module) -> None:
    """
    Freezes all model parameters and unfreezes only gate matrices gate_U and gate_V.
    """
    for n, p in model.named_parameters():
        if "gate_U" in n or "gate_V" in n:
            p.requires_grad = True
        else:
            p.requires_grad = False
