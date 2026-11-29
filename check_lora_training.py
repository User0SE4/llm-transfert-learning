import torch

from transformers import set_seed, AutoTokenizer

from src.models import (
    build_model,
    apply_lora,
    count_parameters
)

MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"

set_seed(42)

model = build_model(MODEL_ID, num_labels=2)

model = apply_lora(
    model,
    rank=8,
    alpha=16,
    dropout=0.05,
    target_modules=["query", "value"]
)

print("\n=== Parameter Statistics ===")

for name, value in count_parameters(model).items():
    print(f"{name}: {value}")

model.print_trainable_parameters()

print("\n=== Trainable Parameters ===")

adapter_params = 0
classifier_params = 0

for name, param in model.named_parameters():

    if param.requires_grad:

        print(f"{name}: {param.shape}")

        if "lora_A" in name or "lora_B" in name:
            adapter_params += param.numel()

        elif "classifier" in name:
            classifier_params += param.numel()

        else:
            raise AssertionError(
                f"Unexpected trainable parameter: {name}"
            )

print("\n=== Parameter Breakdown ===")

print(f"LoRA parameters: {adapter_params}")
print(f"Classifier parameters: {classifier_params}")

assert adapter_params == 294912
assert classifier_params == 592130

assert adapter_params + classifier_params == 887042

print("\nParameter checks passed.")

print("\n=== LoRA Initialization Verification ===")

num_a = 0
num_b = 0

for name, param in model.named_parameters():

    if "lora_A" in name:

        assert torch.count_nonzero(param).item() > 0
        num_a += 1

    elif "lora_B" in name:

        assert torch.count_nonzero(param).item() == 0
        num_b += 1

assert num_a == 24
assert num_b == 24

print(f"Number of A matrices: {num_a}")
print(f"Number of B matrices: {num_b}")

print("All B matrices are initialized to zero.")

print("\n=== Forward and Backward Verification ===")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

inputs = tokenizer(
    [
        "I love this movie!",
        "This movie was terrible."
    ],
    padding=True,
    return_tensors="pt"
)

labels = torch.tensor([1, 0])

model.train()
model.zero_grad(set_to_none=True)

outputs = model(
    **inputs,
    labels=labels
)

print(f"Logits shape: {outputs.logits.shape}")
print(f"Initial loss: {outputs.loss.item():.4f}")

assert outputs.logits.shape == (2, 2)
assert torch.isfinite(outputs.loss).item()

outputs.loss.backward()

for name, param in model.named_parameters():

    if param.requires_grad:
        assert param.grad is not None, (
            f"Missing gradient: {name}"
        )

        assert torch.isfinite(param.grad).all().item()

    else:
        assert param.grad is None, (
            f"Unexpected gradient: {name}"
        )

print("Forward and backward checks passed.")