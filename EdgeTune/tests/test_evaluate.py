"""
Test script for complete evaluation runner across 5 baselines.
"""

import os
import sys
from EdgeTune.evaluate import parse_eval_args, run_evaluation


def test_eval_suite():
    print("Testing evaluation suite...")
    output_dir = "c:/Users/Omkar Kadam/Desktop/MTp/EdgeTune/experiments/test_eval_output"
    
    sys.argv = [
        "evaluate.py",
        "--dataset_name", "sst2",
        "--probe_steps", "2",
        "--ft_epochs", "1",
        "--max_train_samples", "16",
        "--max_val_samples", "8",
        "--batch_size", "4",
        "--use_mock_model",
        "--output_dir", output_dir,
    ]
    args = parse_eval_args()
    run_evaluation(args)

    assert os.path.exists(os.path.join(output_dir, "evaluation_results.json")), "evaluation_results.json must be saved"
    print("  [OK] Evaluation results JSON verified.")


if __name__ == "__main__":
    test_eval_suite()
    print("ALL EVALUATION SUITE TESTS PASSED SUCCESSFULLY!")
