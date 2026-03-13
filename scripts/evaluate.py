#!/usr/bin/env python3
"""
Evaluation script for ingredient extraction models.

Usage:
    python scripts/evaluate.py --model outputs/checkpoints/lora_adapters --split test
    python scripts/evaluate.py --predictions outputs/predictions.jsonl
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.dataset import IngredientDataset
from src.training.config import load_config
from src.evaluation.evaluate import evaluate_model, evaluate_predictions, compare_models


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate a fine-tuned ingredient extraction model"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration YAML file",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to model or LoRA adapter to evaluate",
    )

    parser.add_argument(
        "--predictions",
        type=str,
        default=None,
        help="Path to predictions JSONL file (alternative to --model)",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate on",
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Override data directory from config",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for predictions",
    )

    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save predictions",
    )

    parser.add_argument(
        "--full-model",
        action="store_true",
        help="Model path is a full model, not LoRA adapters",
    )

    parser.add_argument(
        "--compare",
        type=str,
        nargs="+",
        default=None,
        help="Compare multiple models (provide paths)",
    )

    parser.add_argument(
        "--model-names",
        type=str,
        nargs="+",
        default=None,
        help="Names for compared models",
    )

    return parser.parse_args()


def main() -> None:
    """Main evaluation function."""
    args = parse_args()

    # Load configuration
    print(f"Loading configuration from {args.config}")
    config = load_config(args.config)

    # Apply overrides
    if args.data_dir:
        config.data.data_dir = args.data_dir

    if args.output:
        config.evaluation.predictions_file = args.output

    # Evaluate from predictions file
    if args.predictions:
        print(f"\nEvaluating predictions from {args.predictions}")
        metrics = evaluate_predictions(args.predictions)
        return

    # Compare multiple models
    if args.compare:
        print(f"\nComparing {len(args.compare)} models...")

        # Load dataset
        dataset = IngredientDataset(
            data_dir=config.data.data_dir,
            split=args.split,
            system_prompt_version=config.prompt.version,
        )

        compare_models(
            model_paths=args.compare,
            config=config,
            eval_dataset=dataset.to_hf_dataset(),
            model_names=args.model_names,
        )
        return

    # Single model evaluation
    if not args.model:
        # Try default path
        default_path = Path(config.training.output_dir) / "lora_adapters"
        if default_path.exists():
            args.model = str(default_path)
        else:
            print("Error: No model path provided and no default model found.")
            print("Use --model to specify a model path.")
            sys.exit(1)

    print(f"\nEvaluating model: {args.model}")
    print(f"Split: {args.split}")

    # Load dataset
    print(f"\nLoading {args.split} dataset...")
    dataset = IngredientDataset(
        data_dir=config.data.data_dir,
        split=args.split,
        system_prompt_version=config.prompt.version,
    )

    print(f"Loaded {len(dataset)} examples")

    # Evaluate
    metrics = evaluate_model(
        model_path=args.model,
        config=config,
        eval_dataset=dataset.to_hf_dataset(),
        is_lora_adapter=not args.full_model,
        save_predictions=not args.no_save,
    )

    # Print final summary
    print("\nEvaluation complete!")
    print(f"JSON Valid Rate: {metrics.json_valid_rate:.1%}")
    print(f"Schema Valid Rate: {metrics.schema_valid_rate:.1%}")
    print(f"Exact Match Rate: {metrics.exact_match_rate:.1%}")
    print(f"Ingredient F1: {metrics.ingredient_f1:.3f}")


if __name__ == "__main__":
    main()
