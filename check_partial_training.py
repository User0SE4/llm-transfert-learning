import torch
from transformers import AutoTokenizer, set_seed

from src.models import (
    build_model,
    apply_partial_finetuning,
    count_parameters
)

MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"

set_seed(42)

model = build_model(MODEL_ID, num_labels=2)

model = apply_partial_finetuning(
    model,
    num_frozen_layers=8,
    disable_frozen_dropout=True
)

encoder = model.base_model

print("\n=== Parameter Statistics ===")

for name, value in count_parameters(model).items():
    print(f"{name}: {value}")

print("\n=== Frozen and Trainable Layers ===")

assert all(
    not p.requires_grad
    for p in encoder.embeddings.parameters()
)

for i, layer in enumerate(encoder.encoder.layer):

    trainable = all(
        p.requires_grad for p in layer.parameters()
    )

    frozen = all(
        not p.requires_grad for p in layer.parameters()
    )

    assert frozen if i < 8 else trainable

    print(f"Layer {i}: {'Trainable' if trainable else 'Frozen'}")

assert all(
    p.requires_grad
    for p in model.classifier.parameters()
)

#training mode verification
print("\n=== Dropout Configuration ===")
print("\n=== Dropout Mode Verification ===")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

inputs = tokenizer(
    "I love this movie!",
    return_tensors="pt"
)

# Simulate the Trainer activating training mode
model.train()

# Execute a forward pass to trigger the hooks
with torch.no_grad():
    model(**inputs)

assert not encoder.embeddings.training

print("Embeddings: evaluation mode")

for i, layer in enumerate(encoder.encoder.layer):

    assert layer.training == (i >= 8)

    print(
        f"Layer {i}: "
        f"{'Training' if layer.training else 'Evaluation'} mode"
    )

assert model.classifier.training

print("Classifier: training mode")

print("\nAll partial fine-tuning checks passed.")
