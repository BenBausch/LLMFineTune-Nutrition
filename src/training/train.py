"""Main training script for ingredient extraction fine-tuning."""

import os
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer, SFTConfig

from .config import TrainingConfig


def get_bnb_config(config: TrainingConfig) -> BitsAndBytesConfig:
    """
    Create BitsAndBytes configuration for 4-bit quantization.

    Args:
        config: Training configuration

    Returns:
        BitsAndBytesConfig object
    """
    compute_dtype = getattr(torch, config.model.bnb_4bit_compute_dtype)

    return BitsAndBytesConfig(
        load_in_4bit=config.model.load_in_4bit,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type=config.model.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=config.model.bnb_4bit_use_double_quant,
    )


def get_lora_config(config: TrainingConfig) -> LoraConfig:
    """
    Create LoRA configuration.

    Args:
        config: Training configuration

    Returns:
        LoraConfig object
    """
    return LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        bias=config.lora.bias,
        task_type=config.lora.task_type,
        target_modules=config.lora.target_modules,
    )


def setup_model_and_tokenizer(
    config: TrainingConfig,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load and setup the model and tokenizer with QLoRA configuration.

    Args:
        config: Training configuration

    Returns:
        Tuple of (model, tokenizer)
    """
    print(f"Loading model: {config.model.name}")

    # Setup quantization config
    bnb_config = get_bnb_config(config)

    # Determine attention implementation
    attn_implementation = config.model.attn_implementation
    # Check if flash attention is available
    if attn_implementation == "flash_attention_2":
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            print("Flash Attention 2 not available, falling back to SDPA")
            attn_implementation = "sdpa"

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        config.model.name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=config.model.trust_remote_code,
        attn_implementation=attn_implementation,
    )

    # Prepare model for k-bit training
    model = prepare_model_for_kbit_training(model)

    # Apply LoRA
    lora_config = get_lora_config(config)
    model = get_peft_model(model, lora_config)

    # Print trainable parameters
    model.print_trainable_parameters()

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.name,
        trust_remote_code=config.model.trust_remote_code,
    )

    # Set padding token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return model, tokenizer


def get_training_arguments(config: TrainingConfig) -> SFTConfig:
    """
    Create training arguments.

    Args:
        config: Training configuration

    Returns:
        SFTConfig object
    """
    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logging_dir = Path(config.training.logging_dir)
    logging_dir.mkdir(parents=True, exist_ok=True)

    return SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=config.training.num_train_epochs,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        per_device_eval_batch_size=config.training.per_device_eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        warmup_ratio=config.training.warmup_ratio,
        lr_scheduler_type=config.training.lr_scheduler_type,
        fp16=config.training.fp16,
        bf16=config.training.bf16,
        max_grad_norm=config.training.max_grad_norm,
        gradient_checkpointing=config.training.gradient_checkpointing,
        logging_dir=str(logging_dir),
        logging_steps=config.training.logging_steps,
        report_to=config.training.report_to if config.training.report_to != "none" else None,
        save_strategy=config.training.save_strategy,
        save_total_limit=config.training.save_total_limit,
        eval_strategy=config.training.eval_strategy,
        load_best_model_at_end=config.training.load_best_model_at_end,
        metric_for_best_model=config.training.metric_for_best_model,
        greater_is_better=config.training.greater_is_better,
        seed=config.training.seed,
        data_seed=config.training.data_seed,
        # SFT specific
        max_seq_length=config.data.max_seq_length,
        packing=False,  # Don't pack sequences for this task
        dataset_text_field=None,  # We use chat template
    )


def setup_wandb(config: TrainingConfig) -> None:
    """
    Setup Weights & Biases logging.

    Args:
        config: Training configuration
    """
    if config.training.report_to != "wandb":
        return

    try:
        import wandb

        wandb.init(
            project=config.wandb.project,
            entity=config.wandb.entity,
            name=config.wandb.name,
            tags=config.wandb.tags,
            config={
                "model": config.model.name,
                "lora_r": config.lora.r,
                "lora_alpha": config.lora.lora_alpha,
                "learning_rate": config.training.learning_rate,
                "epochs": config.training.num_train_epochs,
                "batch_size": config.training.per_device_train_batch_size,
                "gradient_accumulation": config.training.gradient_accumulation_steps,
            },
        )
    except Exception as e:
        print(f"Warning: Could not initialize wandb: {e}")
        print("Continuing without wandb logging...")


def formatting_func(example: dict[str, Any], tokenizer: AutoTokenizer) -> str:
    """
    Format a single example using the chat template.

    Args:
        example: Example dict with 'messages' key
        tokenizer: The tokenizer to use

    Returns:
        Formatted string ready for training
    """
    return tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )


def train_model(
    config: TrainingConfig,
    train_dataset: Dataset,
    eval_dataset: Dataset,
) -> str:
    """
    Train the model with the given configuration and datasets.

    Args:
        config: Training configuration
        train_dataset: Training dataset
        eval_dataset: Evaluation dataset

    Returns:
        Path to the saved model checkpoint
    """
    # Setup wandb
    setup_wandb(config)

    # Load model and tokenizer
    model, tokenizer = setup_model_and_tokenizer(config)

    # Get training arguments
    training_args = get_training_arguments(config)

    # Create trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        formatting_func=lambda x: formatting_func(x, tokenizer),
    )

    # Train
    print("Starting training...")
    trainer.train()

    # Save the final model
    final_output_dir = Path(config.training.output_dir) / "final"
    final_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving model to {final_output_dir}")
    trainer.save_model(str(final_output_dir))
    tokenizer.save_pretrained(str(final_output_dir))

    # Save LoRA adapters separately
    lora_output_dir = Path(config.training.output_dir) / "lora_adapters"
    lora_output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(lora_output_dir))

    print(f"Training complete! Model saved to {final_output_dir}")
    print(f"LoRA adapters saved to {lora_output_dir}")

    return str(final_output_dir)


def merge_and_save_model(
    base_model_name: str,
    adapter_path: str,
    output_path: str,
    push_to_hub: bool = False,
    hub_model_id: str | None = None,
) -> None:
    """
    Merge LoRA adapters with base model and save.

    Args:
        base_model_name: Name of the base model
        adapter_path: Path to the LoRA adapters
        output_path: Path to save the merged model
        push_to_hub: Whether to push to HuggingFace Hub
        hub_model_id: Model ID for the Hub
    """
    from peft import PeftModel

    print(f"Loading base model: {base_model_name}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"Loading adapters from: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)

    print("Merging adapters with base model...")
    merged_model = model.merge_and_unload()

    print(f"Saving merged model to: {output_path}")
    merged_model.save_pretrained(output_path)

    # Save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    tokenizer.save_pretrained(output_path)

    if push_to_hub and hub_model_id:
        print(f"Pushing to Hub: {hub_model_id}")
        merged_model.push_to_hub(hub_model_id)
        tokenizer.push_to_hub(hub_model_id)

    print("Done!")
