"""Configuration management for training."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    """Model configuration."""

    name: str = "Qwen/Qwen2.5-7B-Instruct"
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    trust_remote_code: bool = True
    attn_implementation: str = "flash_attention_2"


@dataclass
class LoRAConfig:
    """LoRA configuration."""

    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class TrainingHyperparameters:
    """Training hyperparameters."""

    output_dir: str = "outputs/checkpoints"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"
    fp16: bool = False
    bf16: bool = True
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    logging_dir: str = "outputs/logs"
    logging_steps: int = 5
    report_to: str = "wandb"
    save_strategy: str = "epoch"
    save_total_limit: int = 3
    eval_strategy: str = "epoch"
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    seed: int = 42
    data_seed: int = 42


@dataclass
class DataConfig:
    """Data configuration."""

    data_dir: str = "data"
    train_split_file: str = "train.txt"
    val_split_file: str = "val.txt"
    test_split_file: str = "test.txt"
    max_seq_length: int = 4096
    truncation: bool = True
    padding: bool = False
    augmentation: dict[str, Any] = field(
        default_factory=lambda: {
            "enabled": True,
            "num_augmented_copies": 2,
            "whitespace_variation": True,
            "footnote_marker_variation": True,
            "percentage_format_variation": True,
            "punctuation_variation": True,
        }
    )


@dataclass
class PromptConfig:
    """Prompt configuration."""

    version: str = "v3"
    custom_prompt_file: str | None = None


@dataclass
class WandBConfig:
    """Weights & Biases configuration."""

    project: str = "ingredient-extraction"
    entity: str | None = None
    name: str | None = None
    tags: list[str] = field(
        default_factory=lambda: ["qwen2.5-7b", "qlora", "german", "ingredient-extraction"]
    )


@dataclass
class InferenceConfig:
    """Inference configuration."""

    max_new_tokens: int = 4096
    temperature: float = 0.1
    top_p: float = 0.9
    do_sample: bool = False
    num_beams: int = 1
    load_in_4bit: bool = True
    device_map: str = "auto"


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""

    metrics: list[str] = field(
        default_factory=lambda: [
            "json_valid_rate",
            "schema_valid_rate",
            "exact_match",
            "ingredient_f1",
            "nesting_accuracy",
            "percentage_accuracy",
        ]
    )
    save_predictions: bool = True
    predictions_file: str = "outputs/predictions.jsonl"


@dataclass
class TrainingConfig:
    """Complete training configuration."""

    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    training: TrainingHyperparameters = field(default_factory=TrainingHyperparameters)
    data: DataConfig = field(default_factory=DataConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    wandb: WandBConfig = field(default_factory=WandBConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "TrainingConfig":
        """Create config from dictionary."""
        return cls(
            model=ModelConfig(**config_dict.get("model", {})),
            lora=LoRAConfig(**config_dict.get("lora", {})),
            training=TrainingHyperparameters(**config_dict.get("training", {})),
            data=DataConfig(**config_dict.get("data", {})),
            prompt=PromptConfig(**config_dict.get("prompt", {})),
            wandb=WandBConfig(**config_dict.get("wandb", {})),
            inference=InferenceConfig(**config_dict.get("inference", {})),
            evaluation=EvaluationConfig(**config_dict.get("evaluation", {})),
        )


def load_config(config_path: str | Path) -> TrainingConfig:
    """
    Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file

    Returns:
        TrainingConfig object
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)

    return TrainingConfig.from_dict(config_dict)


def save_config(config: TrainingConfig, output_path: str | Path) -> None:
    """
    Save configuration to a YAML file.

    Args:
        config: TrainingConfig object
        output_path: Path to save the configuration
    """
    import dataclasses

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def to_dict(obj: Any) -> Any:
        if dataclasses.is_dataclass(obj):
            return {k: to_dict(v) for k, v in dataclasses.asdict(obj).items()}
        return obj

    config_dict = to_dict(config)

    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
