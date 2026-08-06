"""
Test script for Evaluation Suite (Step 12).
"""

import os
import subprocess
import sys


def test_evaluation_suite():
    print("Testing EdgeTune evaluate.py evaluation suite...")
    output_dir = "c:/Users/Omkar Kadam/Desktop/MTp/EdgeTune/experiments/test_eval_output"

    cmd = [
        sys.executable,
        "EdgeTune/evaluate.py",
        "--dataset_name", "sst2",
        "--use_mock_model",
        "--probe_steps", "4",
        "--ft_epochs", "1",
        "--max_train_samples", "16",
        "--max_val_samples", "8",
        "--batch_size", "4",
        "--output_dir", output_dir,
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = "c:/Users/Omkar Kadam/Desktop/MTp"

    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print("STDOUT:", res.stdout[-2000:] if len(res.stdout) > 2000 else res.stdout)
    if res.returncode != 0:
        print("STDERR:", res.stderr[-2000:] if len(res.stderr) > 2000 else res.stderr)
        raise RuntimeError(f"evaluate.py failed with return code {res.returncode}")

    results_file = os.path.join(output_dir, "evaluation_results.json")
    assert os.path.exists(results_file), "evaluation_results.json must be saved"

    import json
    with open(results_file) as f:
        results = json.load(f)

    expected_baselines = ["1_full_lora", "2_shared_adapter", "3_no_adapter", "4_gradcut_edgetune", "5_random_allocation"]
    for bl in expected_baselines:
        assert bl in results, f"Missing baseline {bl} in results"
        assert "accuracy" in results[bl], f"Missing accuracy for {bl}"
        assert "f1" in results[bl], f"Missing f1 for {bl}"
    print("  [OK] All 5 baselines evaluated and saved successfully.")


if __name__ == "__main__":
    test_evaluation_suite()
    print("ALL STEP 12 TESTS PASSED SUCCESSFULLY!")
