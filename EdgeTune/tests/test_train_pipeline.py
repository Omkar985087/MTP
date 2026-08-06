"""
Test script for complete training pipeline (Step 11).
"""

import os
import shutil
import subprocess
import sys


def test_train_pipeline():
    print("Testing complete EdgeTune train.py pipeline...")
    output_dir = "c:/Users/Omkar Kadam/Desktop/MTp/EdgeTune/experiments/test_train_output"
    
    cmd = [
        sys.executable,
        "EdgeTune/train.py",
        "--dataset_name", "sst2",
        "--probe_steps", "4",
        "--ft_epochs", "1",
        "--max_train_samples", "16",
        "--max_val_samples", "8",
        "--batch_size", "4",
        "--use_mock_model",
        "--output_dir", output_dir,
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = "c:/Users/Omkar Kadam/Desktop/MTp"

    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print("STDOUT:", res.stdout)
    if res.returncode != 0:
        print("STDERR:", res.stderr)
        raise RuntimeError(f"train.py failed with return code {res.returncode}")

    # Check generated output files
    assert os.path.exists(os.path.join(output_dir, "edgetune_model.pt")), "edgetune_model.pt must be saved"
    assert os.path.exists(os.path.join(output_dir, "shared_params.pt")), "shared_params.pt must be saved"
    assert os.path.exists(os.path.join(output_dir, "tier_allocation.json")), "tier_allocation.json must be saved"
    print("  [OK] Saved artifacts check passed.")


if __name__ == "__main__":
    test_train_pipeline()
    print("ALL STEP 11 TESTS PASSED SUCCESSFULLY!")
