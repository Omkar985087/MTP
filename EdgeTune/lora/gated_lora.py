"""
EdgeTune/lora/gated_lora.py

Module implementing diagonal gate vectors u_l and v_l for probe training.
Reference: EdgeTune Paper - Section 4.1.

[PAPER] Probe formulation (Section 4.1):
    W'_l x = W_l x + (alpha/r) * diag(u_l) * B_s * diag(v_l) * A_s * x

where:
    A_s in R^{r x d_in}   -- shared LoRA down-projection (frozen during probe)
    B_s in R^{d_out x r}  -- shared LoRA up-projection (frozen during probe)
    u_l in R^{d_out}      -- per-layer trainable diagonal gate vector
    v_l in R^{r}           -- per-layer trainable diagonal gate vector

[PAPER] Importance metric (Section 4):
    I_l = ||u_l||_F + ||v_l||_F
    (For vectors, ||.||_F = ||.||_2)

[ENGINEERING] Storing u_l and v_l as vectors rather than materializing diagonal
matrices is mathematically equivalent: diag(u) @ z = u * z (element-wise).
"""

from typing import Dict, Optional, Set, Tuple

import torch
import torch.nn as nn

from EdgeTune.lora.shared_lora import SharedLoRAParameters


class GatedLoRALinear(nn.Module):
    """
    Gated Probe Linear layer with diagonal gate vectors modulating shared LoRA.

    [PAPER] Section 4.1:
        y = W_0 x + (alpha/r) * diag(u_l) * B_s * diag(v_l) * A_s * x

    Efficient computation (no diagonal matrix materialization):
        z = x @ A_s^T       -- shared down-projection   (..., d_in) -> (..., r)
        z = z * v_l          -- per-layer diagonal gate   (element-wise in r-space)
        z = z @ B_s^T        -- shared up-projection     (..., r) -> (..., d_out)
        z = z * u_l          -- per-layer diagonal gate   (element-wise in output space)
        y = W_0(x) + (alpha/r) * z

    Trainable parameters per layer: u_l (d_out,) + v_l (r,) = d_out + r.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        shared_params: SharedLoRAParameters,
        layer_id: Optional[str] = None,
    ):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"base_layer must be nn.Linear, got {type(base_layer)}")

        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.layer_id = layer_id or "unnamed_layer"

        # Derive rank and scaling from shared LoRA parameters
        # [PAPER] r and alpha/r come from the shared adapter configuration
        self.r = shared_params.r
        self.scaling = shared_params.scaling  # alpha / r

        # Store reference to shared parameters container.
        # A_s and B_s are accessed through this in the forward pass.
        # Using object.__setattr__ to avoid registering shared_params as a
        # child module of every GatedLoRALinear (it is managed externally).
        object.__setattr__(self, 'shared_params', shared_params)

        # Ensure the shared adapter pair exists for this layer's dimensions
        shared_params.get_or_create_adapter(self.in_features, self.out_features)

        # Freeze base layer weight and bias
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        # [PAPER] Per-layer diagonal gate VECTORS (not dense matrices).
        #   u_l in R^{d_out} -- diagonal entries of U_l
        #   v_l in R^{r}     -- diagonal entries of V_l
        dtype = getattr(self.base_layer.weight, "dtype", torch.float32)
        device = getattr(self.base_layer.weight, "device", None)
        self.gate_u = nn.Parameter(torch.zeros(self.out_features, dtype=dtype, device=device))
        self.gate_v = nn.Parameter(torch.zeros(self.r, dtype=dtype, device=device))
        self.reset_parameters()

        # Flag to enable/disable probe perturbation forward pass
        self.probe_enabled = True

    def reset_parameters(self):
        """
        Initialize gate vectors so that DeltaW = 0 at initialization.

        [INFERENCE] The paper does not specify probe gate initialization.
        We follow the standard LoRA convention of zeroing one factor:
            u_l = 0  =>  diag(u_l) * anything = 0  =>  DeltaW = 0
            v_l = 1  =>  ensures dL/du_l is nonzero at the first gradient step
                         (as long as A_s and B_s are nonzero), so u_l starts
                         learning immediately.
        """
        nn.init.zeros_(self.gate_u)
        nn.init.ones_(self.gate_v)

    def get_gate_vectors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns detached copies of the per-layer gate vectors u_l and v_l.
        Used by probe_trainer to collect trained gates for importance computation.
        """
        return self.gate_u.detach().clone(), self.gate_v.detach().clone()

    def get_frobenius_norms(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns Frobenius norm of u_l and v_l.

        [PAPER] For vectors: ||u||_F = ||u||_2 = sqrt(sum(u_i^2)).
        This is mathematically equivalent to the Frobenius norm of diag(u).
        Used to compute I_l = ||u_l||_F + ||v_l||_F.
        """
        norm_u = torch.linalg.norm(self.gate_u, ord=2)
        norm_v = torch.linalg.norm(self.gate_v, ord=2)
        return norm_u, norm_v

    def get_importance(self) -> float:
        """
        Returns the layer importance score I_l.

        [PAPER] Section 4: I_l = ||u_l||_F + ||v_l||_F
        """
        norm_u, norm_v = self.get_frobenius_norms()
        return (norm_u + norm_v).item()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass implementing the probe gated shared-LoRA formulation.

        [PAPER] Section 4.1:
            y = W_0(x) + (alpha/r) * diag(u_l) * B_s * diag(v_l) * A_s * x

        Efficient element-wise implementation:
            z = x @ A_s^T         (..., d_in) -> (..., r)
            z = z * v_l           element-wise gate in r-space
            z = z @ B_s^T         (..., r) -> (..., d_out)
            z = z * u_l           element-wise gate in output space
            y = W_0(x) + scaling * z
        """
        base_out = self.base_layer(x)
        if self.probe_enabled and self.r > 0:
            # Retrieve shared adapter matrices for this layer's dimensions
            shared_A, shared_B = self.shared_params.get_or_create_adapter(
                self.in_features, self.out_features, dtype=x.dtype, device=x.device
            )
            # Ensure dtype and device matching with input tensor x
            s_A = shared_A.to(dtype=x.dtype, device=x.device)
            s_B = shared_B.to(dtype=x.dtype, device=x.device)
            g_v = self.gate_v.to(dtype=x.dtype, device=x.device)
            g_u = self.gate_u.to(dtype=x.dtype, device=x.device)

            # Step 1: Shared down-projection
            z = x @ s_A.transpose(0, 1)                # (..., r)
            # Step 2: Per-layer diagonal gate in r-space
            z = z * g_v                                 # (..., r)
            # Step 3: Shared up-projection
            z = z @ s_B.transpose(0, 1)                # (..., d_out)
            # Step 4: Per-layer diagonal gate in output space
            z = z * g_u                                 # (..., d_out)
            # Step 5: Scale by alpha/r and add to base output
            return base_out + z * self.scaling
        return base_out

    def extra_repr(self) -> str:
        return (
            f"layer_id={self.layer_id}, in_features={self.in_features}, "
            f"out_features={self.out_features}, r={self.r}, "
            f"gate_u=({self.out_features},), gate_v=({self.r},)"
        )


def inject_gate_matrices_into_model(
    model: nn.Module,
    target_modules: Set[str],
    shared_params: SharedLoRAParameters,
) -> Tuple[nn.Module, Dict[str, GatedLoRALinear]]:
    """
    Replaces target linear layers with GatedLoRALinear containing probe gate
    vectors that modulate shared LoRA matrices.

    Args:
        model: Backbone transformer model.
        target_modules: Module name suffixes to inject gate matrices into.
        shared_params: SharedLoRAParameters containing shared A_s, B_s matrices.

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
                    shared_params=shared_params,
                    layer_id=key,
                )
                setattr(parent, target_name, new_module)
                gated_modules[key] = new_module

    return model, gated_modules


def mark_only_gates_as_trainable(model: nn.Module) -> None:
    """
    Freezes all model parameters and unfreezes only gate vectors gate_u and gate_v.

    [PAPER] During probe training, only u_l and v_l are trainable.
    Base model weights W_l and shared LoRA matrices A_s, B_s are frozen.
    """
    for n, p in model.named_parameters():
        if "gate_u" in n or "gate_v" in n:
            p.requires_grad = True
        else:
            p.requires_grad = False
