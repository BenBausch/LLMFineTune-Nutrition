# LLM Fine-tuning for German Ingredient Extraction

Fine-tune LLMs to extract and structure German ingredient lists into nested JSON format.

## Overview

This project provides a complete pipeline for fine-tuning large language models (specifically Qwen2.5-7B-Instruct) to parse German food ingredient labels and convert them into structured JSON with proper nesting, percentages, and ingredient relationships.

### Features

- **QLoRA Fine-tuning**: Memory-efficient training using 4-bit quantization and LoRA adapters
- **German Language Support**: Optimized for German ingredient labels with proper handling of additive classes (Emulgator, Säuerungsmittel, etc.)
- **Nested JSON Output**: Supports complex nested ingredient structures
- **Data Augmentation**: Built-in augmentation for small datasets
- **Comprehensive Evaluation**: Multiple metrics including JSON validity, schema conformance, ingredient F1, and nesting accuracy
- **Weights & Biases Integration**: Experiment tracking and visualization

## Quick Start

### 1. Setup Environment

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create and activate environment
uv sync

# Or install dependencies in an existing environment
uv pip install -e .
```

### 2. Prepare Your Data

Create your training data in the `data/` directory:

```
data/
├── 001.json          # {"id": "001", "input": "Zutaten: ...", "expected": {...}}
├── 002.json
├── ...
├── train.txt         # IDs for training (one per line: "001\n002\n...")
├── val.txt           # IDs for validation
└── test.txt          # IDs for testing
```

Each JSON file should have this structure:

```json
{
  "id": "001",
  "input": "Zutaten: Wasser, Zucker, Säuerungsmittel: Zitronensäure, Aroma.",
  "expected": {
    "ingredients": [
      {"name": "Wasser", "raw_text": "Wasser", "percentage": null, "ingredients": []},
      {"name": "Zucker", "raw_text": "Zucker", "percentage": null, "ingredients": []},
      {
        "name": "Säuerungsmittel",
        "raw_text": "Säuerungsmittel",
        "percentage": null,
        "ingredients": [
          {"name": "Zitronensäure", "raw_text": "Zitronensäure", "percentage": null, "ingredients": []}
        ]
      },
      {"name": "Aroma", "raw_text": "Aroma", "percentage": null, "ingredients": []}
    ]
  }
}
```

### 3. Train the Model

```bash
# Basic training
python scripts/train.py --config configs/config.yaml

# With custom options
python scripts/train.py \
    --config configs/config.yaml \
    --epochs 5 \
    --learning-rate 1e-4 \
    --no-wandb
```

### 4. Evaluate

```bash
# Evaluate on test set
python scripts/evaluate.py \
    --model outputs/checkpoints/lora_adapters \
    --split test

# Evaluate from saved predictions
python scripts/evaluate.py --predictions outputs/predictions.jsonl
```

### 5. Run Inference

```bash
# Single prediction
python scripts/predict.py \
    --model outputs/checkpoints/lora_adapters \
    --input "Zutaten: Wasser, Zucker, Salz." \
    --pretty

# Batch prediction from file
python scripts/predict.py \
    --model outputs/checkpoints/lora_adapters \
    --input-file inputs.txt \
    --output results.jsonl

# From stdin
echo "Zutaten: Mehl, Butter" | python scripts/predict.py \
    --model outputs/checkpoints/lora_adapters \
    --stdin
```

## Project Structure

```
LLMFinetune/
├── assets/                     # Prompts and schema definitions
│   ├── prompt.txt              # System prompt v2
│   └── schema-with-example.txt # Schema and examples
├── configs/
│   └── config.yaml             # Training configuration
├── data/                       # Training data
│   ├── XXX.json                # Individual examples
│   ├── train.txt               # Training split IDs
│   ├── val.txt                 # Validation split IDs
│   └── test.txt                # Test split IDs
├── src/
│   ├── data/                   # Data loading and preprocessing
│   │   ├── dataset.py          # Dataset classes
│   │   ├── preprocessing.py    # Data formatting
│   │   ├── augmentation.py     # Data augmentation
│   │   └── schema.py           # JSON schema validation
│   ├── training/               # Training logic
│   │   ├── config.py           # Configuration dataclasses
│   │   └── train.py            # Training loop
│   ├── evaluation/             # Evaluation metrics
│   │   ├── metrics.py          # Metric computation
│   │   └── evaluate.py         # Evaluation pipeline
│   └── inference/              # Inference utilities
│       └── predict.py          # Prediction classes
├── scripts/                    # Entry point scripts
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── outputs/                    # Training outputs (created during training)
│   ├── checkpoints/
│   └── logs/
├── pyproject.toml              # Project dependencies
└── README.md
```

## Configuration

The main configuration file is `configs/config.yaml`. Key settings:

### Model Settings
```yaml
model:
  name: "Qwen/Qwen2.5-7B-Instruct"
  load_in_4bit: true
  bnb_4bit_compute_dtype: "bfloat16"
```

### LoRA Settings (optimized for small datasets)
```yaml
lora:
  r: 16                    # Lower rank prevents overfitting
  lora_alpha: 32
  lora_dropout: 0.1        # Higher dropout for regularization
```

### Training Settings
```yaml
training:
  num_train_epochs: 3
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 4
  learning_rate: 2.0e-4
```

### Data Augmentation
```yaml
data:
  augmentation:
    enabled: true
    num_augmented_copies: 2
    whitespace_variation: true
    footnote_marker_variation: true
    percentage_format_variation: true
```

## Evaluation Metrics

The evaluation pipeline computes:

| Metric | Description |
|--------|-------------|
| **JSON Valid Rate** | Percentage of outputs that parse as valid JSON |
| **Schema Valid Rate** | Percentage that match the ingredient schema |
| **Exact Match Rate** | Percentage with exactly correct output |
| **Ingredient F1** | Precision/recall/F1 on ingredient names |
| **Nesting Accuracy** | Correctness of parent-child relationships |
| **Percentage Accuracy** | Correct percentage assignments |

## Requirements

- Python 3.10+
- CUDA-capable GPU with 24GB+ VRAM (for training)
- ~16GB VRAM for inference with 4-bit quantization

### Hardware Estimates

| Task | VRAM Usage |
|------|------------|
| Training (QLoRA) | ~14-18 GB |
| Inference (4-bit) | ~6-8 GB |
| Inference (FP16) | ~16 GB |

## Tips for Small Datasets

With fewer than 100 examples:

1. **Use data augmentation** (enabled by default)
2. **Lower LoRA rank** (r=16 instead of 64)
3. **Higher dropout** (0.1)
4. **Fewer epochs** (2-3 to prevent overfitting)
5. **Monitor validation loss** carefully
6. **Consider few-shot examples** in the system prompt

## License

MIT License

## Acknowledgments

- [Qwen2.5](https://github.com/QwenLM/Qwen2.5) by Alibaba Cloud
- [PEFT](https://github.com/huggingface/peft) by Hugging Face
- [TRL](https://github.com/huggingface/trl) by Hugging Face
