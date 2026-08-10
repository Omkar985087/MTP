# EdgeTune: Efficient On-Device LLM Personalization at the Edge

A PyTorch implementation of **"EdgeTune: Efficient On-Device LLM Personalization at the Edge"** (Wang et al., SenSys 2026).

## Overview

EdgeTune is a framework for memory- and compute-efficient on-device fine-tuning of Large Language Models. It combines three key ideas:

1. **Probe Training (Section 4.1)**: Per-layer diagonal gate vectors ($u_l, v_l$) modulate shared LoRA adapter matrices ($A_s, B_s$) over $N_{probe}$ steps to estimate per-layer parameter sensitivity ($I_l = \|u_l\|_F + \|v_l\|_F$).
2. **GradCut Engine (Section 5)**: A three-tier adapter allocation (Dedicated / Shared / None) using statistical outlier detection ($I_l > \mu_{I,t} + k\sigma_{I,t}$) for Dedicated adapters, with gradient cutting at the shallowest adapted layer ($l_{cut}$) to eliminate unnecessary backward-pass computation.
3. **Adaptive Re-tuning (Section 6)**: Monitors cloud base model parameter drift ($\|R_t\|_F = \|\theta_t - \theta_{t-1}\|_F$) to decide whether to reuse cached personalization patches ($\Delta \theta$) or trigger re-allocation ($R_t > K \|\Delta \theta\|_F$).

## Mathematical Formulation

### 1. Standard LoRA Adaptation (Section 3)
$$W'_l = W_l + \frac{\alpha}{r} B_l A_l$$
where $W_l \in \mathbb{R}^{d_{out} \times d_{in}}$ is frozen, $A_l \in \mathbb{R}^{r \times d_{in}}$, and $B_l \in \mathbb{R}^{d_{out} \times r}$.

### 2. Probe Shared-LoRA Gating (Section 4.1)
$$W'_l x = W_l x + \frac{\alpha}{r} \text{diag}(u_l) B_s \text{diag}(v_l) A_s x$$
where $A_s \in \mathbb{R}^{r \times d_{in}}$ and $B_s \in \mathbb{R}^{d_{out} \times r}$ are shared LoRA matrices across layers, and $u_l \in \mathbb{R}^{d_{out}}$, $v_l \in \mathbb{R}^r$ are per-layer trainable diagonal gate vectors.

### 3. Layer-wise Task Importance (Section 4)
$$I_l = \|u_l\|_F + \|v_l\|_F = \|u_l\|_2 + \|v_l\|_2$$

### 4. Gradient Cost Proxy (Section 4.2)
$$C_l = \frac{L - l}{L}$$
where $l \in [0, L-1]$ is the zero-indexed layer depth.

### 5. Net Benefit Score (Section 5)
$$S_l = w_I I_l - w_C C_l$$

### 6. Three-Tier Adapter Allocation (Section 5)
- **Dedicated Adapter**: Assigned to statistical sensitivity outliers per matrix type $t$ where:
  $$I_l > \mu_{I,t} + k \cdot \sigma_{I,t} \quad \text{with } k \in [1.0, 2.0]$$
- **Shared Adapter**: Active candidate layers with moderate net score $S_l$.
- **None**: Inactive candidate layers (frozen base linear layer).

### 7. GradCut Autograd Truncation (Section 5)
$$l_{cut} = \min_{l} \{l : \text{tier}(l) \in \{\text{DEDICATED}, \text{SHARED}\}\}$$
Backward autograd graph is severed at layer $l_{cut}$, preventing backward computation for layers $0 \dots l_{cut}-1$.

### 8. Adaptive Model Release Evolution (Section 6)
$$\|R_t\|_F = \|\theta_t - \theta_{t-1}\|_F$$
Trigger re-tuning if:
$$\|R_t\|_F > K \cdot \|\Delta \theta_{t-1}\|_F$$
otherwise reuse cached personalization patch $\Delta \theta_{t-1}$.

---

## Design & Implementation Classifications

| Component / Choice | Classification | Details & Rationale |
|---|---|---|
| Probe Gating Formulation | `[PAPER]` | Diagonal gate vectors $u_l, v_l$ modulating shared LoRA $A_s, B_s$ (Section 4.1). |
| Task Importance $I_l$ | `[PAPER]` | $I_l = \|u_l\|_F + \|v_l\|_F$ (Section 4). |
| Gradient Cost $C_l$ | `[PAPER]` | Depth-based proxy $C_l = (L-l)/L$ (Section 4.2). |
| Net Benefit Score $S_l$ | `[PAPER]` | $S_l = w_I I_l - w_C C_l$ (Section 5). |
| Dedicated Outlier Selection | `[PAPER]` | $I_l > \mu_{I,t} + k\sigma_{I,t}$ per matrix type $t$ (Section 5). |
| GradCut Truncation $l_{cut}$ | `[PAPER]` | Severing autograd graph prior to $l_{cut}$ (Section 5). |
| Model Release Drift $\|R_t\|_F$ | `[PAPER]` | Base model parameter difference $\|\theta_t - \theta_{t-1}\|_F$ (Section 6). |
| Gate Vector Initialization | `[INFERENCE]` | $u_l = 0, v_l = 1$ ensures $\Delta W = 0$ at init and non-zero probe gradients. |
| Shared $B_s$ Probe Init | `[INFERENCE]` | Kaiming uniform init for shared $B_s$ ensures non-zero probe gradient signals. |
| Vector Norm Implementation | `[ENGINEERING]` | Using element-wise vector scaling ($u_l \odot z$) avoids materializing $d \times d$ diagonal matrices. |
| Multi-Architecture Block Hook | `[ENGINEERING]` | Support for LLaMA, Qwen, GPT, and custom mock transformer block structures. |

---

## Repository Structure

```
EdgeTune/
|-- datasets/           # Dataset loaders (BoolQ, MRPC, RTE, SST-2)
|-- models/             # Backbone model utilities
|-- lora/               # LoRA modules (ordinary, shared, gated)
|   |-- ordinary_lora.py    # Standard LoRA from scratch
|   |-- shared_lora.py      # Shared adapter (single A,B across layers)
|   |-- gated_lora.py       # Probe diagonal gate vectors u, v
|-- gradcut/            # GradCut engine
|   |-- importance.py       # I_l = ||u_l||_F + ||v_l||_F
|   |-- cost_model.py       # C_l = (L - l) / L
|   |-- score.py            # S_l = w_I * I_l - w_C * C_l
|   |-- allocation.py       # Three-tier partitioning & outlier detection
|-- retraining/         # Adaptive re-tuning
|   |-- adaptive_retuning.py  # ||R_t||_F vs K*||Delta theta||
|-- trainer/            # Training engines
|   |-- probe_trainer.py     # Probe phase trainer
|   |-- gradcut_trainer.py   # GradCut fine-tuning trainer
|-- utils/              # Metrics and utilities
|-- tests/              # Unit tests for every module
|-- train.py            # Full EdgeTune training pipeline
|-- evaluate.py         # Evaluation across 5 baselines
|-- README.md
```

## Installation

```bash
pip install torch transformers datasets
```

## Usage

### Training (EdgeTune Pipeline)

```bash
# Full EdgeTune training with HuggingFace backbone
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
| 4 | GradCut (EdgeTune) | Probe -> Score -> Outlier Allocation -> GradCut |
| 5 | Random Allocation | Random Dedicated/Shared/None assignment |

### Supported Datasets

- **BoolQ** (SuperGLUE)
- **MRPC** (GLUE)
- **RTE** (GLUE)
- **SST-2** (GLUE)

## Running Unit Tests

```bash
python -m EdgeTune.tests.test_ordinary_lora
python -m EdgeTune.tests.test_shared_lora
python -m EdgeTune.tests.test_gated_lora
python -m EdgeTune.tests.test_probe_trainer
python -m EdgeTune.tests.test_importance
python -m EdgeTune.tests.test_cost_model
python -m EdgeTune.tests.test_score
python -m EdgeTune.tests.test_allocation
python -m EdgeTune.tests.test_gradcut_trainer
python -m EdgeTune.tests.test_adaptive_retuning
python -m EdgeTune.tests.test_train_pipeline
python -m EdgeTune.tests.test_evaluate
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

Research reproduction of EdgeTune (Wang et al., SenSys 2026).

