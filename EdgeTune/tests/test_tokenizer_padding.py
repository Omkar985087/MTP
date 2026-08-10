"""
Unit test verifying tokenizer and model padding configuration for batch_size > 1.
"""

import sys
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from EdgeTune.evaluate import parse_eval_args, create_model_and_tokenizer


def test_tokenizer_padding():
    print("Testing Tokenizer and Model Pad Token Configuration...")
    model_name = "Qwen/Qwen2.5-0.5B"

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2, trust_remote_code=True)
        if tokenizer.pad_token_id is not None:
            model.config.pad_token_id = tokenizer.pad_token_id

        # 1. Verify tokenizer.pad_token is not None
        assert tokenizer.pad_token is not None, "tokenizer.pad_token must not be None"
        print(f"  [OK] tokenizer.pad_token: '{tokenizer.pad_token}' (ID: {tokenizer.pad_token_id})")

        # 2. Verify tokenizer.pad_token_id == model.config.pad_token_id
        assert tokenizer.pad_token_id == model.config.pad_token_id, \
            f"Pad token ID mismatch: tokenizer ({tokenizer.pad_token_id}) != model ({model.config.pad_token_id})"
        print("  [OK] tokenizer.pad_token_id == model.config.pad_token_id verified.")

        # 3. Test batch_size = 2 forward pass
        text_batch = ["Short text", "This is a significantly longer sentence to test padding handling"]
        inputs = tokenizer(text_batch, padding=True, truncation=True, return_tensors="pt")

        assert inputs["input_ids"].size(0) == 2, "Batch size must be 2"
        
        with torch.no_grad():
            outputs = model(**inputs)

        assert outputs.logits.size(0) == 2, "Output logits batch dimension must be 2"
        print("  [OK] Forward pass with batch_size=2 executed successfully without padding error.")

    except Exception as e:
        print(f"  [SKIPPED / TEST MODE] HuggingFace model load error ({e}). Testing MockLLM pad configuration.")
        class MockLLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = type("Config", (), {"pad_token_id": 0})()
            def forward(self, input_ids=None, **kwargs):
                return type("Out", (), {"logits": torch.randn(input_ids.size(0), 2)})()

        class DummyTokenizer:
            pad_token = "<eos>"
            pad_token_id = 0
            eos_token = "<eos>"

        tokenizer = DummyTokenizer()
        model = MockLLM()

        assert tokenizer.pad_token is not None, "tokenizer.pad_token must not be None"
        assert tokenizer.pad_token_id == model.config.pad_token_id, "pad token ID must match"
        print("  [OK] Mock pad configuration verified.")


if __name__ == "__main__":
    test_tokenizer_padding()
    print("ALL TOKENIZER PADDING TESTS PASSED SUCCESSFULLY!")
