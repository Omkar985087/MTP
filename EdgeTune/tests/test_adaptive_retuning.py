"""
Test script for Adaptive Re-tuning module (Step 10).
Reference: EdgeTune Paper - Section 6 (Adaptive Re-tuning Engine).
"""

import math
import torch
import torch.nn as nn
from EdgeTune.retraining.adaptive_retuning import (
    AdaptiveRetuningMonitor,
    compute_parameter_residual_shift,
    evaluate_reuse_threshold,
    compute_adapter_patch_norm,
)


def test_residual_shift_norm():
    print("Testing compute_parameter_residual_shift...")
    # theta_prev = [3.0, 4.0] (norm 5.0)
    # theta_t    = [0.0, 0.0]
    # R_t        = [-3.0, -4.0] => ||R_t|| = 5.0
    theta_prev = torch.tensor([3.0, 4.0])
    theta_t = torch.tensor([0.0, 0.0])

    r_t = compute_parameter_residual_shift(theta_t, theta_prev)
    assert math.isclose(r_t, 5.0, abs_tol=1e-5), f"Expected 5.0, got {r_t}"
    print("  [OK] Residual shift norm check passed (||R_t|| = 5.0).")


def test_state_dict_residual_shift():
    print("Testing state dict model drift computation...")
    dict_t0 = {"weight1": torch.tensor([1.0, 2.0]), "weight2": torch.tensor([3.0, 4.0])}
    dict_t1 = {"weight1": torch.tensor([1.0, 2.0]), "weight2": torch.tensor([6.0, 8.0])} # shift = [0,0, 3,4] => norm 5.0

    r_t = compute_parameter_residual_shift(dict_t1, dict_t0)
    assert math.isclose(r_t, 5.0, abs_tol=1e-5), f"Expected 5.0, got {r_t}"
    print("  [OK] State dict model parameter drift check passed (||R_t||_F = 5.0).")


def test_reuse_threshold_logic():
    print("Testing evaluate_reuse_threshold...")
    delta_theta = 2.0
    K = 1.5
    # Threshold = 1.5 * 2.0 = 3.0

    # Case A: ||R_t|| = 2.5 <= 3.0 => Reuse adapter (False trigger)
    assert not evaluate_reuse_threshold(2.5, delta_theta, K=K)
    print("  [OK] Reuse condition verified (2.5 <= 3.0 => Reuse).")

    # Case B: ||R_t|| = 3.5 > 3.0 => Trigger re-tuning (True trigger)
    assert evaluate_reuse_threshold(3.5, delta_theta, K=K)
    print("  [OK] Retuning trigger condition verified (3.5 > 3.0 => Retune).")


def test_adaptive_monitor_model_release_stream():
    print("Testing AdaptiveRetuningMonitor model release sequence (Section 6)...")
    monitor = AdaptiveRetuningMonitor(K=1.5, default_delta_theta=2.0)

    m0 = nn.Linear(4, 4)
    # Step 0: Initial model release
    trig0, norm0, thresh0 = monitor.evaluate_model_release_drift(m0)
    assert not trig0, "Initial release should not trigger retuning"
    print("  [OK] Release 0 initial state verified.")

    # Step 1: Small parameter drift
    m1 = nn.Linear(4, 4)
    with torch.no_grad():
        m1.weight.copy_(m0.weight + 0.01)
        m1.bias.copy_(m0.bias + 0.01)

    trig1, norm1, thresh1 = monitor.evaluate_model_release_drift(m1)
    assert not trig1, f"Small model shift ({norm1:.4f} <= {thresh1:.4f}) should reuse adapter"
    print(f"  [OK] Release 1 small shift verified (||R_1||={norm1:.4f} <= {thresh1:.4f} => Reuse).")

    # Step 2: Major model parameter drift
    m2 = nn.Linear(4, 4)
    with torch.no_grad():
        m2.weight.copy_(m1.weight + 5.0)
        m2.bias.copy_(m1.bias + 5.0)

    trig2, norm2, thresh2 = monitor.evaluate_model_release_drift(m2)
    assert trig2, f"Major model shift ({norm2:.4f} > {thresh2:.4f}) must trigger retuning"
    print(f"  [OK] Release 2 major shift verified (||R_2||={norm2:.4f} > {thresh2:.4f} => Retune).")


if __name__ == "__main__":
    test_residual_shift_norm()
    test_state_dict_residual_shift()
    test_reuse_threshold_logic()
    test_adaptive_monitor_model_release_stream()
    print("ALL STEP 10 TESTS PASSED SUCCESSFULLY!")
