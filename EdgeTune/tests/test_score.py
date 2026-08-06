"""
Test script for Net Benefit Score S_l module (Step 7).
"""

import math
from EdgeTune.gradcut.score import compute_net_benefit_scores


def test_score_calculation():
    print("Testing compute_net_benefit_scores...")
    
    # Layer 1: High Importance (1.0), High Cost (1.0)
    # Layer 2: High Importance (1.0), Low Cost (0.0)
    # Layer 3: Low Importance (0.0), Low Cost (0.0)
    importance_scores = {
        "layer_1": 1.0,
        "layer_2": 1.0,
        "layer_3": 0.0,
    }
    gradient_costs = {
        "layer_1": 1.0,
        "layer_2": 0.0,
        "layer_3": 0.0,
    }

    w_I = 1.0
    w_C = 0.5

    scores = compute_net_benefit_scores(importance_scores, gradient_costs, w_I=w_I, w_C=w_C)

    # Layer 1: 1.0 * 1.0 - 0.5 * 1.0 = 0.5
    # Layer 2: 1.0 * 1.0 - 0.5 * 0.0 = 1.0
    # Layer 3: 1.0 * 0.0 - 0.5 * 0.0 = 0.0
    assert math.isclose(scores["layer_1"], 0.5, abs_tol=1e-5)
    assert math.isclose(scores["layer_2"], 1.0, abs_tol=1e-5)
    assert math.isclose(scores["layer_3"], 0.0, abs_tol=1e-5)

    # Verify ranking: Layer 2 (High importance, low cost) > Layer 1 > Layer 3
    assert scores["layer_2"] > scores["layer_1"] > scores["layer_3"], "Ranking order incorrect!"
    print("  [OK] Net score formula and layer ranking check passed.")


if __name__ == "__main__":
    test_score_calculation()
    print("ALL STEP 7 TESTS PASSED SUCCESSFULLY!")
