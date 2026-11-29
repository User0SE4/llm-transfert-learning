"""Training pipeline for sentiment classification."""
import math
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from transformers import (
    Trainer,
    TrainingArguments,
    set_seed
)

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from src.data import prepare_dataset

from src.models import (
    build_model,
    apply_linear_probing,
    apply_full_finetuning,
    apply_partial_finetuning,
    apply_lora, 
    count_parameters
)

from src.metrics import compute_metrics
from src.utils import load_config, save_json


def main(args):

    # --------------------------------------------------
    # 1. Load experiment configuration
    # --------------------------------------------------

    config = load_config(args.config)

    seed = config["seed"]
    set_seed(seed)

    dataset_config = config["dataset"]
    model_config = config["model"]
    training_config = config["training"]
    strategy_config = config["strategies"][args.strategy]

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = Path(args.checkpoints_dir) / args.strategy

    # --------------------------------------------------
    # 2. Prepare dataset
    # --------------------------------------------------

    dataset, tokenizer, data_collator = prepare_dataset(
        dataset_name=dataset_config["name"],
        model_name=model_config["name"],
        max_length=dataset_config["max_length"]
    )

    # --------------------------------------------------
    # 3. Initialize model and apply adaptation strategy
    # --------------------------------------------------

    model = build_model(
        model_name=model_config["name"],
        num_labels=dataset_config["num_labels"]
    )

    if args.strategy == "linear_probe":
        model = apply_linear_probing(model)

    elif args.strategy == "full_finetuning":
        model = apply_full_finetuning(model)

    elif args.strategy == "partial_finetuning":
        model = apply_partial_finetuning(
            model,
            num_frozen_layers=strategy_config["num_frozen_layers"],
            disable_frozen_dropout=strategy_config["disable_frozen_dropout"]
        )

    elif args.strategy == "lora":
        model = apply_lora(
            model,
            rank=strategy_config["rank"],
            alpha=strategy_config["alpha"],
            dropout=strategy_config["dropout"],
            target_modules=strategy_config["target_modules"]
        )
        model.print_trainable_parameters()
        
    else:
        raise NotImplementedError(
            f"Strategy not implemented: {args.strategy}"
        )

    parameter_stats = count_parameters(model)

    print("\n=== Parameter Statistics ===")

    for name, value in parameter_stats.items():
        print(f"{name}: {value}")

    # --------------------------------------------------
    # 4. Configure training
    # --------------------------------------------------

    # Compute the number of training and warmup steps
    steps_per_epoch = math.ceil(
        len(dataset["train"])
        / training_config["train_batch_size"]
    )

    total_steps = (
        steps_per_epoch * training_config["num_epochs"]
    )

    warmup_steps = math.ceil(
        total_steps * training_config["warmup_ratio"]
    )

    print(f"Total training steps: {total_steps}")
    print(f"Warmup steps: {warmup_steps}")

    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),

        num_train_epochs=training_config["num_epochs"],

        per_device_train_batch_size=(
            training_config["train_batch_size"]
        ),

        per_device_eval_batch_size=(
            training_config["eval_batch_size"]
        ),

        learning_rate=strategy_config["learning_rate"],
        weight_decay=training_config["weight_decay"],

        warmup_steps=warmup_steps,
        lr_scheduler_type="linear",
        optim="adamw_torch",

        eval_strategy="epoch",
        save_strategy="epoch",

        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,

        save_total_limit=2,

        logging_strategy="steps",
        logging_steps=50,

        fp16=(
            training_config["fp16"]
            and torch.cuda.is_available()
        ),

        seed=seed,
        data_seed=seed,
        report_to="none"
    )

    # --------------------------------------------------
    # 5. Initialize Trainer
    # --------------------------------------------------

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    # --------------------------------------------------
    # 6. Train model
    # --------------------------------------------------

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start_time = perf_counter()

    train_output = trainer.train()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    training_time = perf_counter() - start_time

    peak_gpu_memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
        if torch.cuda.is_available()
        else None
    )

    # --------------------------------------------------
    # 7. Evaluate best model on the test set
    # --------------------------------------------------

    test_output = trainer.predict(dataset["test"])

    logits = test_output.predictions
    y_true = test_output.label_ids

    y_pred = np.argmax(logits, axis=-1)

    probabilities = torch.softmax(
        torch.from_numpy(logits).float(),
        dim=-1
    ).numpy()

    metrics = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Negative", "Positive"],
        output_dict=True,
        zero_division=0
    )

    metrics_df = pd.DataFrame({
        key: value
        for key, value in metrics.items()
        if isinstance(value, dict)
    }).transpose()

    print("\n=== Test Classification Report ===")
    print(metrics_df.round(4))

    print(
        f"Accuracy: {metrics['accuracy']:.4f} "
        f"(on {len(y_true)} samples)"
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    print("\nConfusion matrix:")
    print(cm)

    # --------------------------------------------------
    # 8. Save experiment results
    # --------------------------------------------------

    metrics.update(parameter_stats)

    metrics["strategy"] = args.strategy
    metrics["model_id"] = model_config["name"]
    metrics["training_time_seconds"] = training_time
    metrics["peak_gpu_memory_gib"] = peak_gpu_memory
    metrics["best_validation_f1"] = trainer.state.best_metric
    metrics["best_checkpoint"] = trainer.state.best_model_checkpoint

    save_json(
        metrics,
        results_dir / f"{args.strategy}_metrics.json"
    )

    save_json(
        trainer.state.log_history,
        results_dir / f"{args.strategy}_training_history.json"
    )

    save_json(
        train_output.metrics,
        results_dir / f"{args.strategy}_training_metrics.json"
    )

    predictions_df = pd.DataFrame({
        "negative_score": probabilities[:, 0],
        "positive_score": probabilities[:, 1],
        "prediction": y_pred,
        "true_label": y_true
    })

    predictions_df.to_csv(
        results_dir / f"{args.strategy}_predictions.csv",
        index=False
    )

    np.save(
        results_dir / f"{args.strategy}_confusion_matrix.npy",
        cm
    )

    trainer.save_model(
        str(checkpoint_dir / "best_model")
    )

    print("\nExperiment completed successfully.")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Peak GPU memory: {peak_gpu_memory} GiB")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train a sentiment classification model."
    )

    parser.add_argument(
        "--strategy",
        type=str,
        default="linear_probe"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/classification.yaml"
    )

    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/classification"
    )

    parser.add_argument(
        "--checkpoints-dir",
        type=str,
        default="checkpoints"
    )

    args = parser.parse_args()

    main(args)