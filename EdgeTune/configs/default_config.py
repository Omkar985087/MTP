"""
EdgeTune/configs/default_config.py

Default hyperparameter configuration for EdgeTune.
All hyperparameters correspond to paper sections.
"""

from dataclasses import dataclass, field
from typing import Set


@dataclass
class EdgeTuneConfig:
    """
    Complete configuration dataclass for EdgeTune pipeline.
    """
    # Model
    model_name_or_path: str = "Qwen/Qwen2.5-0.5B"
    target_modules: Set[str] = field(default_factory=lambda: {"q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"})

    # Dataset
    dataset_name: str = "sst2"  # One of: boolq, mrpc, rte, sst2
    max_length: int = 128
    max_train_samples: int = None
    max_val_samples: int = None

    # Probe Training (Section 4)
    probe_rank: int = 4          # Rank of gate matrices U, V
    probe_steps: int = 30        # N_probe
    probe_lr: float = 1e-3

    # LoRA Adapter (Section 3)
    r_dedicated: int = 8         # Rank for dedicated adapters
    r_shared: int = 8            # Rank for shared adapters
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0

    # Score Weights (Section 5)
    w_I: float = 1.0             # Importance weight
    w_C: float = 0.5             # Cost penalty weight

    # Tier Allocation (Section 5)
    p_dedicated: float = 0.2     # Top 20% -> Dedicated
    p_shared: float = 0.5        # Next 50% -> Shared
    # Remaining 30% -> No Adapter

    # Fine-Tuning
    ft_epochs: int = 3
    ft_lr: float = 5e-4
    ft_weight_decay: float = 0.01
    batch_size: int = 8

    # Adaptive Re-tuning (Section 6)
    K: float = 1.5               # Re-tuning threshold multiplier

    # System
    device: str = "cpu"
    seed: int = 42
    output_dir: str = "experiments/output"
