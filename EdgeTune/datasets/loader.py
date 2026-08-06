"""
EdgeTune/datasets/loader.py

Dataset loading and preprocessing module for EdgeTune.
Supports GLUE & SuperGLUE benchmarks specified in paper:
    - BoolQ (super_glue/boolq)
    - MRPC (glue/mrpc)
    - RTE (glue/rte)
    - SST-2 (glue/sst2)
"""

from typing import Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset


def load_edgetune_dataset(
    dataset_name: str,
    tokenizer,
    batch_size: int = 8,
    max_length: int = 128,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader]:
    """
    Loads and preprocesses target dataset (BoolQ, MRPC, RTE, SST-2).
    
    Args:
        dataset_name: One of 'boolq', 'mrpc', 'rte', 'sst2'.
        tokenizer: HuggingFace PreTrainedTokenizer.
        batch_size: Batch size for Dataloader.
        max_length: Maximum sequence token length.
        max_train_samples: Optional cap on train sample count.
        max_val_samples: Optional cap on validation sample count.
        
    Returns:
        Tuple of (train_dataloader, val_dataloader)
    """
    name_clean = dataset_name.lower().replace("-", "")

    try:
        from datasets import load_dataset
        if name_clean == "boolq":
            ds = load_dataset("super_glue", "boolq")
            text_keys = ("question", "passage")
        elif name_clean == "mrpc":
            ds = load_dataset("glue", "mrpc")
            text_keys = ("sentence1", "sentence2")
        elif name_clean == "rte":
            ds = load_dataset("glue", "rte")
            text_keys = ("sentence1", "sentence2")
        elif name_clean == "sst2":
            ds = load_dataset("glue", "sst2")
            text_keys = ("sentence", None)
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}. Must be one of ['boolq', 'mrpc', 'rte', 'sst2'].")

        train_ds = ds["train"]
        val_ds = ds["validation"] if "validation" in ds else ds["test"]

        if max_train_samples and len(train_ds) > max_train_samples:
            train_ds = train_ds.select(range(max_train_samples))
        if max_val_samples and len(val_ds) > max_val_samples:
            val_ds = val_ds.select(range(max_val_samples))

        def preprocess_function(examples):
            if text_keys[1] is not None:
                args = (examples[text_keys[0]], examples[text_keys[1]])
            else:
                args = (examples[text_keys[0]],)
            
            result = tokenizer(
                *args,
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            if "label" in examples:
                result["labels"] = examples["label"]
            return result

        train_encoded = train_ds.map(preprocess_function, batched=True, remove_columns=train_ds.column_names)
        val_encoded = val_ds.map(preprocess_function, batched=True, remove_columns=val_ds.column_names)

        train_encoded.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
        val_encoded.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

        train_loader = DataLoader(train_encoded, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_encoded, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader

    except Exception as e:
        print(f"Warning: Failed to load dataset '{dataset_name}' from HuggingFace ({e}). Falling back to synthetic dataloader for local execution/testing.")
        vocab_size = getattr(tokenizer, "vocab_size", 1000)
        
        # Synthetic dataset fallback
        num_train = max_train_samples or 32
        num_val = max_val_samples or 16

        def make_synthetic_loader(num_samples: int, is_train: bool) -> DataLoader:
            inputs = torch.randint(0, min(vocab_size, 500), (num_samples, max_length))
            attn_mask = torch.ones(num_samples, max_length, dtype=torch.long)
            labels = torch.randint(0, 2, (num_samples,))

            dataset_list = []
            for i in range(num_samples):
                dataset_list.append({
                    "input_ids": inputs[i],
                    "attention_mask": attn_mask[i],
                    "labels": labels[i],
                })
            
            return DataLoader(dataset_list, batch_size=batch_size, shuffle=is_train)

        return make_synthetic_loader(num_train, True), make_synthetic_loader(num_val, False)
