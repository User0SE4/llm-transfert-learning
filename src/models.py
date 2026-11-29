"""Model initialization and adaptation strategies."""

from transformers import AutoModelForSequenceClassification
import torch.nn as nn

def build_model(model_name, num_labels=2):
    """Initialize a pretrained encoder with a new classification head."""

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label={0: "negative", 1: "positive"},
        label2id={"negative": 0, "positive": 1},
        ignore_mismatched_sizes=True   #La matrice de projection finale change donc de dimension(3,768) -> (2,768). Ce paramètre autorise le chargement du checkpoint malgré cette différence de dimensions.
    )

    # Reinitialize the entire classification head
    model.classifier.apply(model._init_weights)

    return model

def apply_linear_probing(model):
    """Freeze the encoder and disable its dropout layers."""

    # Freeze all encoder parameters
    for param in model.base_model.parameters():
        param.requires_grad = False

    # Disable encoder dropout
    for module in model.base_model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0

    # Keep the classification head trainable
    for param in model.classifier.parameters():
        param.requires_grad = True

    return model

def count_parameters(model):
    """Count total, trainable, and frozen parameters."""

    total = sum(
        p.numel() for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": total - trainable,
        "trainable_percentage": 100 * trainable / total
    }


def apply_full_finetuning(model):
    """Enable training of all model parameters."""

    for param in model.parameters():
        param.requires_grad = True

    return model