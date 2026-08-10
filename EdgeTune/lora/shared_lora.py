"""
EdgeTune/lora/shared_lora.py

Module implementing Shared LoRA Adapters.
In EdgeTune, Shared LoRA adapters share a single pair of low-rank matrices (A_shared, B_shared)
across multiple layers/matrices with identical tensor dimensions. This significantly reduces the 
parameter and memory footprint during on-device LLM personalization.
"""

import math
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
from EdgeTune.lora.ordinary_lora import LoRALinear


class SharedLoRAParameters(nn.Module):
    """
    Container module that maintains shared adapter matrix pairs (A_shared, B_shared)
    grouped by matrix dimensions (in_features, out_features).
    """

    def __init__(self, r: int = 8, lora_alpha: float = 16.0):
        super().__init__()
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r if r > 0 else 1.0
        # Storage for shared A and B parameters: key -> (lora_A, lora_B)
        self.shared_adapters: nn.ModuleDict = nn.ModuleDict()

    def get_or_create_adapter(
        self,
        in_features: int,
        out_features: int,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[nn.Parameter, nn.Parameter]:
        """
        Retrieves or creates shared A and B parameters for a given (in_features, out_features) tuple.
        """
        key = f"adapter_{in_features}_{out_features}"
        if key not in self.shared_adapters:
            container = nn.ParameterDict({
                "lora_A": nn.Parameter(torch.zeros(self.r, in_features, dtype=dtype or torch.float32, device=device)),
                "lora_B": nn.Parameter(torch.zeros(out_features, self.r, dtype=dtype or torch.float32, device=device)),
            })
            # Kaiming uniform init for A, zero init for B
            nn.init.kaiming_uniform_(container["lora_A"], a=math.sqrt(5))
            nn.init.zeros_(container["lora_B"])
            self.shared_adapters[key] = container
        
        container = self.shared_adapters[key]
        return container["lora_A"], container["lora_B"]


class SharedLoRALinear(nn.Module):
    """
    LoRA Linear layer that references shared low-rank matrices from a SharedLoRAParameters container.
    
    Mathematical Formulation:
        h = W_0 x + \frac{\alpha}{r} B_{shared} A_{shared} x
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        shared_params: SharedLoRAParameters,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"base_layer must be nn.Linear, got {type(base_layer)}")
        
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.shared_params = shared_params

        # Freeze base layer weight and bias
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = nn.Identity()

        # Link to shared adapter matrices for this shape
        dtype = getattr(self.base_layer.weight, "dtype", torch.float32)
        device = getattr(self.base_layer.weight, "device", None)
        self.lora_A, self.lora_B = self.shared_params.get_or_create_adapter(
            self.in_features, self.out_features, dtype=dtype, device=device
        )
        self.merged = False

    @property
    def r(self) -> int:
        return self.shared_params.r

    @property
    def lora_alpha(self) -> float:
        return self.shared_params.lora_alpha

    @property
    def scaling(self) -> float:
        return self.shared_params.scaling

    def merge(self):
        """
        Merge shared LoRA weights into base layer weights.
        """
        if self.r > 0 and not self.merged:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.data += delta_w.to(self.base_layer.weight.dtype)
            self.merged = True

    def unmerge(self):
        """
        Unmerge shared LoRA weights from base layer weights.
        """
        if self.r > 0 and self.merged:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.data -= delta_w.to(self.base_layer.weight.dtype)
            self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass using shared A and B parameters:
            y = W_0(x) + (alpha / r) * B_shared * A_shared * dropout(x)
        """
        if self.r > 0 and not self.merged:
            result = self.base_layer(x)
            s_A = self.lora_A.to(dtype=x.dtype, device=x.device)
            s_B = self.lora_B.to(dtype=x.dtype, device=x.device)
            lora_out = (self.lora_dropout(x) @ s_A.transpose(0, 1)) @ s_B.transpose(0, 1)
            result = result + lora_out * self.scaling
            return result
        else:
            return self.base_layer(x)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"shared_r={self.r}, lora_alpha={self.lora_alpha}, scaling={self.scaling}, merged={self.merged}"
        )


def inject_shared_lora_into_model(
    model: nn.Module,
    target_modules: Set[str],
    r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    shared_params: Optional[SharedLoRAParameters] = None,
) -> Tuple[nn.Module, SharedLoRAParameters]:
    """
    Recursively replaces target linear modules in model with SharedLoRALinear referencing a shared adapter manager.
    
    Args:
        model: PyTorch backbone model.
        target_modules: Set of module target suffixes (e.g. {'q_proj', 'v_proj'}).
        r: Rank of shared adapters.
        lora_alpha: Alpha scaling factor.
        lora_dropout: Dropout probability.
        shared_params: Optional existing SharedLoRAParameters instance.
        
    Returns:
        Tuple of (modified_model, shared_params_container)
    """
    if shared_params is None:
        shared_params = SharedLoRAParameters(r=r, lora_alpha=lora_alpha)

    key_list = [key for key, _ in model.named_modules()]
    for key in key_list:
        target_module_found = any(key.endswith(target_name) for target_name in target_modules)
        if target_module_found:
            parent_name, target_name = key.rsplit(".", 1) if "." in key else ("", key)
            parent = model.get_submodule(parent_name) if parent_name else model
            target_module = getattr(parent, target_name)

            if isinstance(target_module, nn.Linear) and not isinstance(target_module, (LoRALinear, SharedLoRALinear)):
                new_module = SharedLoRALinear(
                    base_layer=target_module,
                    shared_params=shared_params,
                    lora_dropout=lora_dropout,
                )
                setattr(parent, target_name, new_module)
    return model, shared_params
