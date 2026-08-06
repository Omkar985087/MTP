"""
EdgeTune/utils/metrics.py

Evaluation metrics module.
Computes accuracy, F1-score, and other classification metrics for GLUE/SuperGLUE tasks.
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def compute_accuracy(predictions: List[int], labels: List[int]) -> float:
    """
    Computes classification accuracy.
    """
    if len(predictions) != len(labels) or len(predictions) == 0:
        return 0.0
    correct = sum(1 for p, l in zip(predictions, labels) if p == l)
    return correct / len(predictions)


def compute_f1(predictions: List[int], labels: List[int], pos_label: int = 1) -> float:
    """
    Computes binary F1-score.
    """
    tp = sum(1 for p, l in zip(predictions, labels) if p == pos_label and l == pos_label)
    fp = sum(1 for p, l in zip(predictions, labels) if p == pos_label and l != pos_label)
    fn = sum(1 for p, l in zip(predictions, labels) if p != pos_label and l == pos_label)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cpu",
) -> Dict[str, float]:
    """
    Evaluates model on a dataloader and returns accuracy, F1, and average loss.
    
    Args:
        model: PyTorch model.
        dataloader: Evaluation DataLoader.
        device: Compute device.
        
    Returns:
        Dict with keys 'accuracy', 'f1', 'loss'.
    """
    model.eval()
    model.to(device)

    all_preds: List[int] = []
    all_labels: List[int] = []
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        if isinstance(batch, dict):
            input_ids = batch["input_ids"].to(device)
            labels = batch.get("labels", input_ids).to(device)
            attention_mask = batch.get("attention_mask", None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            if hasattr(outputs, "loss") and outputs.loss is not None:
                total_loss += outputs.loss.item()
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
        else:
            inputs, labels = batch[0].to(device), batch[1].to(device)
            outputs = model(inputs)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
            total_loss += loss.item()

        preds = torch.argmax(logits, dim=-1).cpu().tolist()
        label_list = labels.cpu().tolist()

        if isinstance(preds[0], list):
            preds = [p[-1] for p in preds]
        if isinstance(label_list[0], list):
            label_list = [l[-1] for l in label_list]

        all_preds.extend(preds)
        all_labels.extend(label_list)
        num_batches += 1

    accuracy = compute_accuracy(all_preds, all_labels)
    f1 = compute_f1(all_preds, all_labels)
    avg_loss = total_loss / max(1, num_batches)

    return {
        "accuracy": accuracy,
        "f1": f1,
        "loss": avg_loss,
        "num_samples": len(all_preds),
    }
