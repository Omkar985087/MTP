"""
EdgeTune/lora/ordinary_lora.py

Module implementing standard Low-Rank Adaptation (LoRA) from scratch.
Reference: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022.
Used as Baseline 1 (Full LoRA) and foundational building block for EdgeTune components.
"""

import math
from typing import List, Optional, Set

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    Ordinary LoRA Linear Layer wrapper around PyTorch nn.Linear.
    
    Mathematical Formulation:
        h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x
        where W_0 \in \mathbb{R}^{d_{out} \times d_{in}} is frozen,
        A \in \mathbb{R}^{r \times d_{in}} ~ N(0, 1/r),
        B \in \mathbb{R}^{d_{out} \times r} = 0 at initialization.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        merge_weights: bool = False,
    ):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"base_layer must be nn.Linear, got {type(base_layer)}")
        
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r if r > 0 else 1.0
        
        # Freeze base layer weight and bias
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = nn.Identity()

        # LoRA parameters
        if r > 0:
            dtype = getattr(self.base_layer.weight, "dtype", torch.float32)
            device = getattr(self.base_layer.weight, "device", None)
            self.lora_A = nn.Parameter(torch.zeros(r, self.in_features, dtype=dtype, device=device))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, dtype=dtype, device=device))
            self.reset_parameters()
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

        self.merged = False
        self.merge_weights = merge_weights

    def reset_parameters(self):
        """
        Initialize LoRA matrices according to paper:
        A ~ Normal(0, 1/r) (Kaiming uniform)
        B = 0
        This guarantees Delta W = B * A = 0 at initialization.
        """
        if self.r > 0:
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def merge(self):
        """
        Merge LoRA weights into base layer weights: W_merged = W_0 + (alpha / r) * B * A
        """
        if self.r > 0 and not self.merged:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.data += delta_w.to(self.base_layer.weight.dtype)
            self.merged = True

    def unmerge(self):
        """
        Unmerge LoRA weights from base layer weights: W_base = W_merged - (alpha / r) * B * A
        """
        if self.r > 0 and self.merged:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.data -= delta_w.to(self.base_layer.weight.dtype)
            self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: y = W_0(x) + (alpha / r) * B * A * dropout(x)
        """
        if self.r > 0 and not self.merged:
            result = self.base_layer(x)
            l_A = self.lora_A.to(dtype=x.dtype, device=x.device)
            l_B = self.lora_B.to(dtype=x.dtype, device=x.device)
            lora_out = (self.lora_dropout(x) @ l_A.transpose(0, 1)) @ l_B.transpose(0, 1)
            result = result + lora_out * self.scaling
            return result
        else:
            return self.base_layer(x)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, lora_alpha={self.lora_alpha}, scaling={self.scaling}, merged={self.merged}"
        )


def inject_lora_into_model(
    model: nn.Module,
    target_modules: Set[str],
    r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
) -> nn.Module:
    """
    Recursively replaces nn.Linear modules matching target_modules names with LoRALinear.
    
    Args:
        model: Base PyTorch model.
        target_modules: Set of linear layer names to wrap with LoRA (e.g., {'q_proj', 'v_proj'}).
        r: Rank of LoRA adapters.
        lora_alpha: Alpha scaling parameter.
        lora_dropout: Dropout probability for adapter input.
        
    Returns:
        Modified model with LoRALinear modules injected.
    """
    key_list = [key for key, _ in model.named_modules()]
    for key in key_list:
        target_module_found = any(key.endswith(target_name) for target_name in target_modules)
        if target_module_found:
            parent_name, target_name = key.rsplit(".", 1) if "." in key else ("", key)
            parent = model.get_submodule(parent_name) if parent_name else model
            target_module = getattr(parent, target_name)
            
            if isinstance(target_module, nn.Linear) and not isinstance(target_module, LoRALinear):
                new_module = LoRALinear(
                    base_layer=target_module,
                    r=r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                )
                setattr(parent, target_name, new_module)
    return model


def mark_only_lora_as_trainable(model: nn.Module, bias: str = "none") -> None:
    """
    Freezes all base model parameters and unfreezes only LoRA parameters (and optionally biases).
    
    Args:
        model: PyTorch model containing LoRALinear layers.
        bias: 'none' (freeze all biases), 'all' (unfreeze all biases), or 'lora_only' (unfreeze biases in LoRA modules).
    """
    for n, p in model.named_parameters():
        if "lora_" not in n:
            p.requires_grad = False

    if bias == "none":
        return
    elif bias == "all":
        for n, p in model.named_parameters():
            if "bias" in n:
                p.requires_grad = True
    elif bias == "lora_only":
        for m in model.modules():
            if isinstance(m, LoRALinear) and m.base_layer.bias is not None:
                m.base_layer.bias.requires_grad = True
    else:
        raise ValueError(f"Unsupported bias mode: {bias}")
