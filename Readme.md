# LLM Transfer Learning for Sentiment Analysis

## Overview

This project investigates different transfer learning strategies for adapting a pre-trained language model to a downstream sentiment classification task.

Using a RoBERTa model initially trained on Twitter data, we explore its adaptation to the Rotten Tomatoes movie review dataset and analyse the trade-off between classification performance and parameter efficiency.

## Methodology

Five transfer learning strategies are implemented and compared:

- Zero-shot baseline
- Linear probing
- Partial fine-tuning
- Low-Rank Adaptation (LoRA)
- Full fine-tuning

## Dataset and Model

- **Dataset:** Rotten Tomatoes — 10,662 labelled movie reviews.
- **Pre-trained model:** `cardiffnlp/twitter-roberta-base-sentiment-latest`
- **Task:** Binary sentiment classification (positive/negative).
- **Evaluation metrics:** Accuracy, precision, recall and macro-F1.

## Results

| Method | Accuracy | Macro-F1 | Trainable parameters |
|---|---:|---:|---:|
| Zero-shot baseline | 80.02% | 79.89% | 0 |
| Linear probing | 83.58% | 83.57% | 592K |
| Partial fine-tuning | 85.37% | 85.36% | 28.94M |
| LoRA | 86.40% | 86.40% | 887K |
| Full fine-tuning | **87.99%** | **87.99%** | 124.65M |

Full fine-tuning achieves the highest classification performance, while LoRA provides a competitive alternative with approximately 99.29% fewer trainable parameters and a macro-F1 gap of only 1.59 percentage points.


## Academic Context

This project was conducted as part of the Multimodality and Generative AI course of the Master's programme in Vision and Intelligent Machines (VMI) at Université Paris Cité, 2026–2027.
