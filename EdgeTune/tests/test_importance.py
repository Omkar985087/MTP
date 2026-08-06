"""
Test script for Layer-wise Importance Calculation module (Step 5).
"""

import math
import torch
from EdgeTune.gradcut.importance import compute_layer_importance


def test_importance_calculation():
    print("Testing compute_layer_importance...")
    
    # 1. Synthetic test tensors with known Frobenius norms
    # Tensor of shape (2, 2) filled with 1 => ||U||_F = sqrt(4) = 2.0
    u1 = torch.ones(2, 2)
    # Tensor of shape (2, 2) filled with 2 => ||V||_F = sqrt(16) = 4.0
    v1 = torch.full((2, 2), 2.0)
    # Raw I_1 = 2.0 + 4.0 = 6.0

    # Tensor of shape (2, 2) filled with 3 => ||U||_F = sqrt(36) = 6.0
    u2 = torch.full((2, 2), 3.0)
    # Tensor of shape (2, 2) filled with 4 => ||V||_F = sqrt(64) = 8.0
    v2 = torch.full((2, 2), 4.0)
    # Raw I_2 = 6.0 + 8.0 = 14.0

    gate_dict = {
        "layer_1": (u1, v1),
        "layer_2": (u2, v2),
    }

    # Test raw scores
    raw_scores = compute_layer_importance(gate_dict, normalize=False)
    assert math.isclose(raw_scores["layer_1"], 6.0, abs_tol=1e-5), f"Expected 6.0, got {raw_scores['layer_1']}"
    assert math.isclose(raw_scores["layer_2"], 14.0, abs_tol=1e-5), f"Expected 14.0, got {raw_scores['layer_2']}"
    print(f"  [OK] Raw importance scores check passed (layer_1={raw_scores['layer_1']}, layer_2={raw_scores['layer_2']}).")

    # Test normalized scores (min=6.0, max=14.0 => layer_1=0.0, layer_2=1.0)
    norm_scores = compute_layer_importance(gate_dict, normalize=True)
    assert math.isclose(norm_scores["layer_1"], 0.0, abs_tol=1e-5), f"Expected 0.0, got {norm_scores['layer_1']}"
    assert math.isclose(norm_scores["layer_2"], 1.0, abs_tol=1e-5), f"Expected 1.0, got {norm_scores['layer_2']}"
    print(f"  [OK] Normalized importance scores check passed (layer_1={norm_scores['layer_1']:.4f}, layer_2={norm_scores['layer_2']:.4f}).")


if __name__ == "__main__":
    test_importance_calculation()
    print("ALL STEP 5 TESTS PASSED SUCCESSFULLY!")
