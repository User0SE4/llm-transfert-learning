"""Dataset loading and preprocessing for sentiment classification."""

from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding


def prepare_dataset(dataset_name, model_name, max_length=128):
    """Load and tokenize the dataset using a pretrained tokenizer."""

    dataset = load_dataset(dataset_name)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_batch(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length,
            padding=False
        )

    tokenized_dataset = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"]
    )

    tokenized_dataset = tokenized_dataset.rename_column(
        "label", "labels"
    )

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer
    )

    return tokenized_dataset, tokenizer, data_collator