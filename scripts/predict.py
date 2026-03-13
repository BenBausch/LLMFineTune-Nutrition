#!/usr/bin/env python3
"""
Inference script for ingredient extraction.

Usage:
    python scripts/predict.py --model outputs/checkpoints/lora_adapters --input "Zutaten: ..."
    python scripts/predict.py --model outputs/checkpoints/lora_adapters --input-file inputs.txt
    echo "Zutaten: Zucker, Mehl" | python scripts/predict.py --model outputs/checkpoints/lora_adapters --stdin
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.training.config import load_config
from src.inference.predict import IngredientExtractor


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run ingredient extraction inference")

    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration YAML file",
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to model or LoRA adapter",
    )

    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input",
        type=str,
        help="Single ingredient string to process",
    )
    input_group.add_argument(
        "--input-file",
        type=str,
        help="File with ingredient strings (one per line)",
    )
    input_group.add_argument(
        "--stdin",
        action="store_true",
        help="Read input from stdin",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file (JSONL format)",
    )

    parser.add_argument(
        "--full-model",
        action="store_true",
        help="Model path is a full model, not LoRA adapters",
    )

    parser.add_argument(
        "--raw",
        action="store_true",
        help="Output raw model response without JSON parsing",
    )

    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip schema validation",
    )

    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output",
    )

    return parser.parse_args()


def main() -> None:
    """Main inference function."""
    args = parse_args()

    # Load configuration
    config = load_config(args.config)

    # Initialize extractor
    print(f"Loading model from {args.model}...", file=sys.stderr)
    extractor = IngredientExtractor(
        model_path=args.model,
        config=config,
        is_lora_adapter=not args.full_model,
    )

    # Get input(s)
    if args.input:
        inputs = [args.input]
    elif args.input_file:
        with open(args.input_file, "r", encoding="utf-8") as f:
            inputs = [line.strip() for line in f if line.strip()]
    else:  # stdin
        inputs = [line.strip() for line in sys.stdin if line.strip()]

    print(f"Processing {len(inputs)} input(s)...", file=sys.stderr)

    # Process inputs
    results = []
    for i, text in enumerate(inputs):
        try:
            result = extractor.extract(
                text,
                return_raw=args.raw,
                validate=not args.no_validate,
            )
            results.append(
                {
                    "id": i,
                    "input": text,
                    "output": result,
                    "error": None,
                }
            )
        except Exception as e:
            results.append(
                {
                    "id": i,
                    "input": text,
                    "output": None,
                    "error": str(e),
                }
            )
            print(f"Error processing input {i}: {e}", file=sys.stderr)

    # Output results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            for result in results:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

        print(f"Results saved to {args.output}", file=sys.stderr)
    else:
        # Print to stdout
        for result in results:
            if result["error"]:
                print(f"Error: {result['error']}", file=sys.stderr)
            else:
                output = result["output"]
                if args.pretty and isinstance(output, dict):
                    print(json.dumps(output, ensure_ascii=False, indent=2))
                elif isinstance(output, dict):
                    print(json.dumps(output, ensure_ascii=False))
                else:
                    print(output)

            # Add separator between multiple outputs
            if len(results) > 1:
                print("---")

    # Print summary
    successful = sum(1 for r in results if r["error"] is None)
    print(f"\nProcessed {len(results)} inputs, {successful} successful", file=sys.stderr)


if __name__ == "__main__":
    main()
