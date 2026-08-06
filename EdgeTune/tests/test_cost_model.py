"""
Test script for Gradient-Cost Estimation module (Step 6).
"""

import math
from EdgeTune.gradcut.cost_model import estimate_layer_gradient_cost, extract_layer_index


def test_layer_index_extraction():
    print("Testing extract_layer_index...")
    assert extract_layer_index("model.layers.0.self_attn.q_proj") == 0
    assert extract_layer_index("model.layers.15.mlp.down_proj") == 15
    assert extract_layer_index("transformer.h.21.self_attn.v_proj") == 21
    print("  [OK] Layer index extraction check passed.")


def test_cost_model_estimation():
    print("Testing estimate_layer_gradient_cost...")
    total_layers = 22
    layer_keys = [
        "model.layers.0.self_attn.q_proj",   # Layer 0 (shallower => higher cost)
        "model.layers.10.self_attn.q_proj",  # Layer 10
        "model.layers.21.self_attn.q_proj",  # Layer 21 (deeper => lower cost)
    ]

    # Test raw cost calculation (L - l) / L
    raw_costs = estimate_layer_gradient_cost(layer_keys, total_layers=total_layers, normalize=False)
    
    # Layer 0 raw cost: (22 - 0) / 22 = 1.0
    assert math.isclose(raw_costs[layer_keys[0]], 1.0, abs_tol=1e-5)
    # Layer 21 raw cost: (22 - 21) / 22 = 1/22 ~ 0.04545
    assert math.isclose(raw_costs[layer_keys[2]], 1/22, abs_tol=1e-5)
    
    assert raw_costs[layer_keys[0]] > raw_costs[layer_keys[1]] > raw_costs[layer_keys[2]], \
        "Shallower layers must have strictly higher gradient cost than deeper layers."
    print("  [OK] Raw cost monotonicity check passed (Layer 0=1.0, Layer 21=0.0455).")

    # Test normalized costs
    norm_costs = estimate_layer_gradient_cost(layer_keys, total_layers=total_layers, normalize=True)
    assert math.isclose(norm_costs[layer_keys[0]], 1.0, abs_tol=1e-5)
    assert math.isclose(norm_costs[layer_keys[2]], 0.0, abs_tol=1e-5)
    print("  [OK] Normalized cost check passed (Layer 0=1.0, Layer 21=0.0).")


if __name__ == "__main__":
    test_layer_index_extraction()
    test_cost_model_estimation()
    print("ALL STEP 6 TESTS PASSED SUCCESSFULLY!")
