"""Evaluation pipeline for ingredient extraction models."""

import json
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from ..data.preprocessing import get_system_prompt, format_for_inference
from ..training.config import TrainingConfig
from .metrics import compute_metrics, print_metrics, IngredientMetrics


def load_model_for_inference(
    model_path: str,
    config: TrainingConfig,
    is_lora_adapter: bool = True,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load a fine-tuned model for inference.

    Args:
        model_path: Path to the model or adapter
        config: Training configuration
        is_lora_adapter: Whether the path points to LoRA adapters

    Returns:
        Tuple of (model, tokenizer)
    """
    if is_lora_adapter:
        # Load base model
        bnb_config = None
        if config.inference.load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

        base_model = AutoModelForCausalLM.from_pretrained(
            config.model.name,
            quantization_config=bnb_config,
            device_map=config.inference.device_map,
            trust_remote_code=config.model.trust_remote_code,
        )

        # Load LoRA adapters
        model = PeftModel.from_pretrained(base_model, model_path)
    else:
        # Load full model
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=config.inference.device_map,
            trust_remote_code=True,
        )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.name if is_lora_adapter else model_path,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    return model, tokenizer


def generate_prediction(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    input_text: str,
    system_prompt: str,
    config: TrainingConfig,
) -> str:
    """
    Generate a prediction for a single input.

    Args:
        model: The model
        tokenizer: The tokenizer
        input_text: Input ingredient string
        system_prompt: System prompt to use
        config: Training configuration

    Returns:
        Generated JSON string
    """
    messages = format_for_inference(input_text, system_prompt)

    # Apply chat template
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=config.inference.max_new_tokens,
            temperature=config.inference.temperature if config.inference.do_sample else None,
            top_p=config.inference.top_p if config.inference.do_sample else None,
            do_sample=config.inference.do_sample,
            num_beams=config.inference.num_beams,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode only the new tokens
    input_length = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][input_length:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    return response.strip()


def evaluate_model(
    model_path: str,
    config: TrainingConfig,
    eval_dataset: Dataset,
    is_lora_adapter: bool = True,
    save_predictions: bool = True,
) -> IngredientMetrics:
    """
    Evaluate a model on a dataset.

    Args:
        model_path: Path to the model or adapter
        config: Training configuration
        eval_dataset: Dataset to evaluate on
        is_lora_adapter: Whether the path points to LoRA adapters
        save_predictions: Whether to save predictions to file

    Returns:
        IngredientMetrics object
    """
    print(f"Loading model from {model_path}...")
    model, tokenizer = load_model_for_inference(model_path, config, is_lora_adapter)

    system_prompt = get_system_prompt(config.prompt.version)

    predictions = []
    expected_outputs = []
    input_texts = []

    print("Generating predictions...")
    for example in tqdm(eval_dataset):
        # Extract input from messages
        messages = example["messages"]
        input_text = messages[1]["content"]  # User message
        expected_json = messages[2]["content"]  # Assistant message

        # Generate prediction
        prediction = generate_prediction(model, tokenizer, input_text, system_prompt, config)

        predictions.append(prediction)
        expected_outputs.append(json.loads(expected_json))
        input_texts.append(input_text)

    # Compute metrics
    print("Computing metrics...")
    metrics = compute_metrics(predictions, expected_outputs, input_texts)

    # Print results
    print_metrics(metrics)

    # Save predictions if requested
    if save_predictions:
        predictions_file = Path(config.evaluation.predictions_file)
        predictions_file.parent.mkdir(parents=True, exist_ok=True)

        with open(predictions_file, "w", encoding="utf-8") as f:
            for i, (pred, exp, inp) in enumerate(zip(predictions, expected_outputs, input_texts)):
                record = {
                    "id": i,
                    "input": inp,
                    "prediction": pred,
                    "expected": exp,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"Predictions saved to {predictions_file}")

    return metrics


def evaluate_predictions(
    predictions_file: str,
) -> IngredientMetrics:
    """
    Evaluate predictions from a saved file.

    Args:
        predictions_file: Path to JSONL file with predictions

    Returns:
        IngredientMetrics object
    """
    predictions = []
    expected_outputs = []
    input_texts = []

    with open(predictions_file, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            predictions.append(record["prediction"])
            expected_outputs.append(record["expected"])
            input_texts.append(record.get("input", ""))

    metrics = compute_metrics(predictions, expected_outputs, input_texts)
    print_metrics(metrics)

    return metrics


def compare_models(
    model_paths: list[str],
    config: TrainingConfig,
    eval_dataset: Dataset,
    model_names: list[str] | None = None,
) -> dict[str, IngredientMetrics]:
    """
    Compare multiple models on the same dataset.

    Args:
        model_paths: List of paths to models/adapters
        config: Training configuration
        eval_dataset: Dataset to evaluate on
        model_names: Optional names for the models

    Returns:
        Dict mapping model names to their metrics
    """
    if model_names is None:
        model_names = [f"model_{i}" for i in range(len(model_paths))]

    results = {}

    for name, path in zip(model_names, model_paths):
        print(f"\n{'=' * 60}")
        print(f"Evaluating: {name}")
        print(f"{'=' * 60}")

        metrics = evaluate_model(
            model_path=path,
            config=config,
            eval_dataset=eval_dataset,
            save_predictions=False,
        )
        results[name] = metrics

    # Print comparison
    print("\n" + "=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)

    header = f"{'Model':<20} {'JSON%':>8} {'Schema%':>8} {'Exact%':>8} {'F1':>8} {'Nest%':>8}"
    print(header)
    print("-" * 80)

    for name, metrics in results.items():
        row = (
            f"{name:<20} "
            f"{metrics.json_valid_rate:>7.1%} "
            f"{metrics.schema_valid_rate:>7.1%} "
            f"{metrics.exact_match_rate:>7.1%} "
            f"{metrics.ingredient_f1:>7.3f} "
            f"{metrics.nesting_accuracy:>7.1%}"
        )
        print(row)

    print("=" * 80)

    return results
