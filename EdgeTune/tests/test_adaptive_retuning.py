"""
Test script for Adaptive Re-tuning module (Step 10).
"""

import math
import torch
from EdgeTune.retraining.adaptive_retuning import (
    AdaptiveRetuningMonitor,
    compute_parameter_residual_shift,
    evaluate_reuse_threshold,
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


def test_adaptive_monitor_stream():
    print("Testing AdaptiveRetuningMonitor streaming sequence...")
    monitor = AdaptiveRetuningMonitor(K=1.5, default_delta_theta=2.0)

    # Time 0: Initial state
    t0 = torch.tensor([1.0, 1.0])
    trig0, norm0 = monitor.check_trigger_retuning(t0)
    assert not trig0, "Initial step should not trigger retuning"
    print("  [OK] Step 0 init check passed.")

    # Time 1: Small drift (shift = [0.1, 0.1] => ||R_1|| = sqrt(0.02) ~ 0.1414 <= 3.0)
    t1 = torch.tensor([1.1, 1.1])
    trig1, norm1 = monitor.check_trigger_retuning(t1)
    assert not trig1, "Small drift should reuse adapter"
    print(f"  [OK] Step 1 small drift check passed (||R_1||={norm1:.4f} <= 3.0 => Reuse).")

    # Time 2: Major task distribution shift (shift = [5.0, 5.0] => ||R_2|| = sqrt(50) ~ 7.071 > 3.0)
    t2 = torch.tensor([6.1, 6.1])
    trig2, norm2 = monitor.check_trigger_retuning(t2)
    assert trig2, "Major shift must trigger retuning"
    print(f"  [OK] Step 2 major shift check passed (||R_2||={norm2:.4f} > 3.0 => Trigger Retune).")


if __name__ == "__main__":
    test_residual_shift_norm()
    test_reuse_threshold_logic()
    test_adaptive_monitor_stream()
    print("ALL STEP 10 TESTS PASSED SUCCESSFULLY!")
