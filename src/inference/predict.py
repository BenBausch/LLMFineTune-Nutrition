"""Inference utilities for ingredient extraction."""

import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from ..data.preprocessing import get_system_prompt, format_for_inference
from ..data.schema import parse_and_validate
from ..training.config import TrainingConfig, load_config


class IngredientExtractor:
    """
    High-level interface for ingredient extraction.

    Loads a fine-tuned model and provides easy-to-use prediction methods.
    """

    def __init__(
        self,
        model_path: str,
        config_path: str | None = None,
        config: TrainingConfig | None = None,
        is_lora_adapter: bool = True,
        device: str = "auto",
    ):
        """
        Initialize the ingredient extractor.

        Args:
            model_path: Path to the model or LoRA adapter
            config_path: Path to config YAML (optional if config provided)
            config: TrainingConfig object (optional if config_path provided)
            is_lora_adapter: Whether model_path points to LoRA adapters
            device: Device to use ("auto", "cuda", "cpu")
        """
        # Load config
        if config is not None:
            self.config = config
        elif config_path is not None:
            self.config = load_config(config_path)
        else:
            # Use defaults
            self.config = TrainingConfig()

        self.model_path = model_path
        self.is_lora_adapter = is_lora_adapter
        self.device = device

        # Load system prompt
        self.system_prompt = get_system_prompt(self.config.prompt.version)

        # Load model and tokenizer
        self._load_model()

    def _load_model(self) -> None:
        """Load the model and tokenizer."""
        print(f"Loading model from {self.model_path}...")

        # Setup quantization if needed
        bnb_config = None
        if self.config.inference.load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

        device_map = self.device if self.device != "auto" else "auto"

        if self.is_lora_adapter:
            # Load base model
            base_model = AutoModelForCausalLM.from_pretrained(
                self.config.model.name,
                quantization_config=bnb_config,
                device_map=device_map,
                trust_remote_code=self.config.model.trust_remote_code,
            )

            # Load LoRA adapters
            self.model = PeftModel.from_pretrained(base_model, self.model_path)

            # Load tokenizer from base model
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model.name,
                trust_remote_code=self.config.model.trust_remote_code,
            )
        else:
            # Load full model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                quantization_config=bnb_config,
                device_map=device_map,
                trust_remote_code=True,
            )

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True,
            )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.eval()
        print("Model loaded successfully!")

    def extract(
        self,
        ingredient_text: str,
        return_raw: bool = False,
        validate: bool = True,
    ) -> dict[str, Any] | str:
        """
        Extract structured ingredients from text.

        Args:
            ingredient_text: The ingredient list text
            return_raw: If True, return raw string instead of parsed JSON
            validate: If True, validate output against schema

        Returns:
            Parsed JSON dict or raw string (if return_raw=True)
        """
        # Format input
        messages = format_for_inference(ingredient_text, self.system_prompt)

        # Apply chat template
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.inference.max_new_tokens,
                temperature=self.config.inference.temperature
                if self.config.inference.do_sample
                else None,
                top_p=self.config.inference.top_p if self.config.inference.do_sample else None,
                do_sample=self.config.inference.do_sample,
                num_beams=self.config.inference.num_beams,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode only new tokens
        input_length = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][input_length:]
        response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        response = response.strip()

        if return_raw:
            return response

        # Parse and optionally validate
        try:
            parsed = json.loads(response)
        except json.JSONDecodeError as e:
            raise ValueError(f"Model output is not valid JSON: {e}\nOutput: {response}")

        if validate:
            is_valid, errors = parse_and_validate(response)[:2]
            if not is_valid:
                print(f"Warning: Output does not match schema: {errors}")

        return parsed

    def extract_batch(
        self,
        texts: list[str],
        return_raw: bool = False,
        validate: bool = True,
    ) -> list[dict[str, Any] | str]:
        """
        Extract ingredients from multiple texts.

        Args:
            texts: List of ingredient texts
            return_raw: If True, return raw strings
            validate: If True, validate outputs

        Returns:
            List of results
        """
        results = []
        for text in texts:
            try:
                result = self.extract(text, return_raw=return_raw, validate=validate)
                results.append(result)
            except Exception as e:
                print(f"Error processing text: {e}")
                results.append({"error": str(e)})
        return results


def predict_single(
    model_path: str,
    input_text: str,
    config_path: str | None = None,
    is_lora_adapter: bool = True,
) -> dict[str, Any]:
    """
    Convenience function for single prediction.

    Args:
        model_path: Path to model or adapter
        input_text: Ingredient text
        config_path: Optional config path
        is_lora_adapter: Whether path is to LoRA adapters

    Returns:
        Parsed JSON output
    """
    extractor = IngredientExtractor(
        model_path=model_path,
        config_path=config_path,
        is_lora_adapter=is_lora_adapter,
    )
    return extractor.extract(input_text)


def predict_batch(
    model_path: str,
    input_texts: list[str],
    config_path: str | None = None,
    is_lora_adapter: bool = True,
    output_file: str | None = None,
) -> list[dict[str, Any]]:
    """
    Convenience function for batch prediction.

    Args:
        model_path: Path to model or adapter
        input_texts: List of ingredient texts
        config_path: Optional config path
        is_lora_adapter: Whether path is to LoRA adapters
        output_file: Optional path to save results

    Returns:
        List of parsed JSON outputs
    """
    extractor = IngredientExtractor(
        model_path=model_path,
        config_path=config_path,
        is_lora_adapter=is_lora_adapter,
    )

    results = extractor.extract_batch(input_texts)

    if output_file:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            for i, (text, result) in enumerate(zip(input_texts, results)):
                record = {
                    "id": i,
                    "input": text,
                    "output": result,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"Results saved to {output_file}")

    return results
