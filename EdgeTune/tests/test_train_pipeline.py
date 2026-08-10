"""
Test script for complete training pipeline (Step 11).
Reference: EdgeTune Paper - Section 4-6 (Complete Pipeline Verification).
"""

import os
import sys
import torch
from EdgeTune.train import parse_args, run_edgetune_pipeline


def test_train_pipeline():
    print("Testing complete EdgeTune train.py pipeline...")
    output_dir = "c:/Users/Omkar Kadam/Desktop/MTp/EdgeTune/experiments/test_train_output"
    
    # Force sys.argv for parse_args
    sys.argv = [
        "train.py",
        "--dataset_name", "sst2",
        "--probe_steps", "4",
        "--ft_epochs", "1",
        "--max_train_samples", "16",
        "--max_val_samples", "8",
        "--batch_size", "4",
        "--use_mock_model",
        "--output_dir", output_dir,
    ]
    args = parse_args()

    run_edgetune_pipeline(args)

    # Check generated output files
    assert os.path.exists(os.path.join(output_dir, "edgetune_full_model.pt")), "edgetune_full_model.pt must be saved"
    assert os.path.exists(os.path.join(output_dir, "shared_params.pt")), "shared_params.pt must be saved"
    assert os.path.exists(os.path.join(output_dir, "adapter_patch.pt")), "adapter_patch.pt must be saved"
    assert os.path.exists(os.path.join(output_dir, "tier_allocation.json")), "tier_allocation.json must be saved"
    assert os.path.exists(os.path.join(output_dir, "training_summary.json")), "training_summary.json must be saved"
    print("  [OK] Saved artifacts check passed (including lightweight adapter_patch.pt and summary.json).")


if __name__ == "__main__":
    test_train_pipeline()
    print("ALL STEP 11 TESTS PASSED SUCCESSFULLY!")
