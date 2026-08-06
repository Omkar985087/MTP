# EdgeTune: Efficient On-Device LLM Personalization at the Edge

A faithful PyTorch reproduction of **"EdgeTune: Efficient On-Device LLM Personalization at the Edge"** (Wang et al., SenSys 2026).

## Overview

EdgeTune is a framework for memory- and compute-efficient on-device fine-tuning of Large Language Models. It combines three key ideas:

1. **Probe Training**: Lightweight gate matrices (U, V) estimate per-layer parameter sensitivity.
2. **GradCut**: A three-tier adapter allocation (Dedicated / Shared / None) with gradient cutting at the shallowest adapted layer to eliminate unnecessary backward-pass computation.
3. **Adaptive Re-tuning**: Monitors parameter drift to decide whether to reuse cached adapters or trigger re-allocation.

## Repository Structure

```
EdgeTune/
|-- datasets/           # Dataset loaders (BoolQ, MRPC, RTE, SST-2)
|-- models/             # Backbone model utilities
|-- lora/               # LoRA modules (ordinary, shared, gated)
|   |-- ordinary_lora.py    # Standard LoRA from scratch
|   |-- shared_lora.py      # Shared adapter (single A,B across layers)
|   |-- gated_lora.py       # Probe gate matrices U, V
|-- gradcut/            # GradCut engine
|   |-- importance.py       # I_l = ||U_l||_F + ||V_l||_F
|   |-- cost_model.py       # C_l = (L - l) / L
|   |-- score.py            # S_l = w_I * I_l - w_C * C_l
|   |-- allocation.py       # Three-tier partitioning
|-- retraining/         # Adaptive re-tuning
|   |-- adaptive_retuning.py  # R_t, threshold K
|-- trainer/            # Training engines
|   |-- probe_trainer.py     # Probe phase trainer
|   |-- gradcut_trainer.py   # GradCut fine-tuning trainer
|-- utils/              # Metrics and utilities
|-- configs/            # Hyperparameter configuration
|-- experiments/        # Experiment outputs
|-- tests/              # Unit tests for every module
|-- train.py            # Full EdgeTune training pipeline
|-- evaluate.py         # Evaluation across 5 baselines
|-- README.md
```

## Mathematical Formulation

### LoRA Adaptation
```
h = W_0 x + (alpha / r) * B * A * x
```

### Probe Gate Perturbation
```
y = W_0 x + U_l * V_l * x
```

### Layer-wise Importance
```
I_l = ||U_l||_F + ||V_l||_F
```

### Gradient Cost (depth-based)
```
C_l = (L - l) / L
```

### Net Benefit Score
```
S_l = w_I * I_l - w_C * C_l
```

### Adaptive Re-tuning
```
R_t = ||theta_t - theta_{t-1}||_2
Trigger if: ||R_t|| > K * ||Delta_theta||
```

## Installation

```bash
pip install torch transformers datasets
```

## Usage

### Training (EdgeTune Pipeline)

```bash
# With a real model (requires HuggingFace download)
python EdgeTune/train.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --dataset_name sst2 \
    --probe_steps 30 \
    --ft_epochs 3

# With mock model (offline testing)
python EdgeTune/train.py --use_mock_model --dataset_name sst2
```

### Evaluation (All 5 Baselines)

```bash
python EdgeTune/evaluate.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --dataset_name sst2 \
    --ft_epochs 3

# With mock model
python EdgeTune/evaluate.py --use_mock_model --dataset_name sst2
```

### Supported Baselines

| # | Baseline | Description |
|---|----------|-------------|
| 1 | Full LoRA | All target modules get dedicated LoRA adapters |
| 2 | Shared Adapter | All modules share one (A, B) adapter pair |
| 3 | No Adapter | Frozen base model (zero-shot) |
| 4 | GradCut (EdgeTune) | Probe -> Score -> Tiered Allocation -> GradCut |
| 5 | Random Allocation | Random Dedicated/Shared/None assignment |

### Supported Datasets

- **BoolQ** (SuperGLUE)
- **MRPC** (GLUE)
- **RTE** (GLUE)
- **SST-2** (GLUE)

### Supported Models

- **TinyLlama-1.1B** (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`)
- **Qwen2.5-0.5B** (`Qwen/Qwen2.5-0.5B`)

## Running Tests

```bash
# Set PYTHONPATH to project root
export PYTHONPATH=/path/to/project

# Individual module tests
python EdgeTune/tests/test_ordinary_lora.py
python EdgeTune/tests/test_shared_lora.py
python EdgeTune/tests/test_gated_lora.py
python EdgeTune/tests/test_probe_trainer.py
python EdgeTune/tests/test_importance.py
python EdgeTune/tests/test_cost_model.py
python EdgeTune/tests/test_score.py
python EdgeTune/tests/test_allocation.py
python EdgeTune/tests/test_gradcut_trainer.py
python EdgeTune/tests/test_adaptive_retuning.py

# End-to-end tests
python EdgeTune/tests/test_train_pipeline.py
python EdgeTune/tests/test_evaluation.py
```

## Citation

```bibtex
@inproceedings{wang2026edgetune,
  title={EdgeTune: Efficient On-Device LLM Personalization at the Edge},
  author={Wang, Zhenyu and Khan, Rana Muhammad Shahroz and Chen, Tianlong and Nirjon, Shahriar},
  booktitle={Proceedings of the 2026 ACM/IEEE International Conference on Embedded Artificial Intelligence and Sensing Systems (SenSys '26)},
  year={2026},
  doi={10.1145/3774906.3802769}
}
```

## License

This is a research reproduction. Please cite the original paper if you use this code.
