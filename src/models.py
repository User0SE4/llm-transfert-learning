"""Model initialization and adaptation strategies."""

from transformers import AutoModelForSequenceClassification
from peft import LoraConfig, TaskType, get_peft_model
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


def freeze_module(module, disable_dropout=True):
    """Freeze a module and optionally enforce evaluation mode."""

    for param in module.parameters():
        param.requires_grad = False

    if disable_dropout:
        module.eval()

        def enforce_eval_mode(module, inputs):
            module.eval()

        module.register_forward_pre_hook(enforce_eval_mode)

    return module

def apply_partial_finetuning(
    model,
    num_frozen_layers=8,
    disable_frozen_dropout=True
):
    """Freeze embeddings and lower Transformer layers."""

    # Enable training of all parameters initially
    for param in model.parameters():
        param.requires_grad = True

    encoder = model.base_model
    layers = encoder.encoder.layer

    if not 0 <= num_frozen_layers <= len(layers):
        raise ValueError(
            f"num_frozen_layers must be between 0 and {len(layers)}"
        )

    # Freeze the embedding module
    freeze_module(
        encoder.embeddings,
        disable_dropout=disable_frozen_dropout
    )

    # Freeze the lower Transformer layers
    for layer in layers[:num_frozen_layers]:
        freeze_module(
            layer,
            disable_dropout=disable_frozen_dropout
        )

    return model

def apply_lora(
    model,
    rank=8,
    alpha=16,
    dropout=0.05,
    target_modules=None
):
    """Apply Low-Rank Adaptation to the pretrained model."""

    if target_modules is None:
        target_modules = ["query", "value"]

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
        modules_to_save=["classifier"],
        inference_mode=False
    )

    model = get_peft_model(model, lora_config)

    return model