"""Verify model initialization and parameter freezing."""

import torch.nn as nn

from transformers import set_seed

from src.models import (
    build_model,
    apply_linear_probing,
    count_parameters
)

MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# Ensure reproducibility
set_seed(42)

# Initialize the binary classification model
model = build_model(MODEL_ID, num_labels=2)

# Freeze the encoder
model = apply_linear_probing(model)

# Display parameter statistics
print("\n=== Parameter Statistics ===")

stats = count_parameters(model)

for name, value in stats.items():
    print(f"{name}: {value}")

# Inspect trainable parameters
print("\n=== Trainable Parameters ===")

for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"{name}: {param.shape}")

# Verify that the encoder is completely frozen
assert all(
    not param.requires_grad
    for param in model.base_model.parameters()
), "The encoder is not completely frozen."

# Verify that the classification head is trainable
assert all(
    param.requires_grad
    for param in model.classifier.parameters()
), "The classification head is not fully trainable."




print("\n=== Dropout Configuration ===")

for name, module in model.named_modules():
    if isinstance(module, nn.Dropout):
        print(f"{name}: p={module.p}")

print("\nAll model checks passed successfully.")