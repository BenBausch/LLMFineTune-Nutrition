#!/usr/bin/env python3
"""
Training script for ingredient extraction fine-tuning.

Usage:
    python scripts/train.py --config configs/config.yaml
    python scripts/train.py --config configs/config.yaml --no-wandb
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.dataset import load_dataset_splits
from src.training.config import load_config, save_config
from src.training.train import train_model


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Fine-tune a model for German ingredient extraction"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration YAML file",
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Override data directory from config",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory from config",
    )

    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable Weights & Biases logging",
    )

    parser.add_argument(
        "--no-augmentation",
        action="store_true",
        help="Disable data augmentation",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override learning rate",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size",
    )

    parser.add_argument(
        "--lora-r",
        type=int,
        default=None,
        help="Override LoRA rank",
    )

    return parser.parse_args()


def main() -> None:
    """Main training function."""
    args = parse_args()

    # Load configuration
    print(f"Loading configuration from {args.config}")
    config = load_config(args.config)

    # Apply command line overrides
    if args.data_dir:
        config.data.data_dir = args.data_dir

    if args.output_dir:
        config.training.output_dir = args.output_dir

    if args.no_wandb:
        config.training.report_to = "none"

    if args.no_augmentation:
        config.data.augmentation["enabled"] = False

    if args.epochs:
        config.training.num_train_epochs = args.epochs

    if args.learning_rate:
        config.training.learning_rate = args.learning_rate

    if args.batch_size:
        config.training.per_device_train_batch_size = args.batch_size

    if args.lora_r:
        config.lora.r = args.lora_r

    # Print configuration summary
    print("\n" + "=" * 60)
    print("TRAINING CONFIGURATION")
    print("=" * 60)
    print(f"Model:           {config.model.name}")
    print(f"Data directory:  {config.data.data_dir}")
    print(f"Output directory: {config.training.output_dir}")
    print(f"Epochs:          {config.training.num_train_epochs}")
    print(f"Learning rate:   {config.training.learning_rate}")
    print(f"Batch size:      {config.training.per_device_train_batch_size}")
    print(f"Gradient accum:  {config.training.gradient_accumulation_steps}")
    print(f"LoRA rank:       {config.lora.r}")
    print(f"LoRA alpha:      {config.lora.lora_alpha}")
    print(f"Augmentation:    {config.data.augmentation['enabled']}")
    print(f"W&B logging:     {config.training.report_to}")
    print("=" * 60 + "\n")

    # Load datasets
    print("Loading datasets...")
    augmentation_config = config.data.augmentation if config.data.augmentation["enabled"] else None

    datasets = load_dataset_splits(
        data_dir=config.data.data_dir,
        system_prompt_version=config.prompt.version,
        augmentation_config=augmentation_config,
        load_test=False,
    )

    train_dataset = datasets["train"]
    eval_dataset = datasets["val"]

    print(f"\nTraining examples: {len(train_dataset)}")
    print(f"Validation examples: {len(eval_dataset)}")

    # Save configuration to output directory
    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "training_config.yaml")

    # Train
    print("\nStarting training...")
    model_path = train_model(
        config=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    print(f"\nTraining complete!")
    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()
