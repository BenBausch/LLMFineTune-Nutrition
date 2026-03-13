"""Dataset classes for ingredient extraction training."""

from pathlib import Path
from typing import Any

from datasets import Dataset

from .augmentation import AugmentationConfig, generate_augmented_examples
from .preprocessing import (
    get_system_prompt,
    load_examples_from_split,
    format_for_training,
)


class IngredientDataset:
    """
    Dataset class for ingredient extraction training.

    Handles loading examples from JSON files based on split files,
    applying augmentation, and formatting for training.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        system_prompt_version: str = "v3",
        augmentation_config: dict[str, Any] | None = None,
    ):
        """
        Initialize the dataset.

        Args:
            data_dir: Directory containing data files and split files
            split: "train", "val", or "test"
            system_prompt_version: "v2" or "v3"
            augmentation_config: Optional augmentation configuration dict
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.system_prompt = get_system_prompt(system_prompt_version)

        # Load raw examples
        split_file = f"{split}.txt"
        self.raw_examples = load_examples_from_split(self.data_dir, split_file)

        # Apply augmentation (only for training)
        if split == "train" and augmentation_config:
            aug_config = AugmentationConfig.from_dict(augmentation_config)
            self.examples = generate_augmented_examples(self.raw_examples, aug_config)
        else:
            self.examples = self.raw_examples

        # Format examples for training
        self.formatted_examples = [
            {**format_for_training(ex, self.system_prompt), "id": ex["id"]} for ex in self.examples
        ]

    def __len__(self) -> int:
        return len(self.formatted_examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.formatted_examples[idx]

    def to_hf_dataset(self) -> Dataset:
        """Convert to HuggingFace Dataset."""
        return Dataset.from_list(self.formatted_examples)

    @property
    def num_original_examples(self) -> int:
        """Number of original (non-augmented) examples."""
        return len(self.raw_examples)

    @property
    def num_augmented_examples(self) -> int:
        """Number of augmented examples added."""
        return len(self.examples) - len(self.raw_examples)


def load_dataset_splits(
    data_dir: str | Path,
    system_prompt_version: str = "v3",
    augmentation_config: dict[str, Any] | None = None,
    load_test: bool = False,
) -> dict[str, Dataset]:
    """
    Load all dataset splits.

    Args:
        data_dir: Directory containing data files
        system_prompt_version: "v2" or "v3"
        augmentation_config: Augmentation config (applied to train only)
        load_test: Whether to load test split

    Returns:
        Dict with "train", "val", and optionally "test" HuggingFace Datasets
    """
    data_dir = Path(data_dir)
    datasets = {}

    # Load training data with augmentation
    train_dataset = IngredientDataset(
        data_dir=data_dir,
        split="train",
        system_prompt_version=system_prompt_version,
        augmentation_config=augmentation_config,
    )
    datasets["train"] = train_dataset.to_hf_dataset()
    print(
        f"Loaded {len(train_dataset)} training examples "
        f"({train_dataset.num_original_examples} original + "
        f"{train_dataset.num_augmented_examples} augmented)"
    )

    # Load validation data (no augmentation)
    val_dataset = IngredientDataset(
        data_dir=data_dir,
        split="val",
        system_prompt_version=system_prompt_version,
        augmentation_config=None,
    )
    datasets["val"] = val_dataset.to_hf_dataset()
    print(f"Loaded {len(val_dataset)} validation examples")

    # Optionally load test data
    if load_test:
        test_dataset = IngredientDataset(
            data_dir=data_dir,
            split="test",
            system_prompt_version=system_prompt_version,
            augmentation_config=None,
        )
        datasets["test"] = test_dataset.to_hf_dataset()
        print(f"Loaded {len(test_dataset)} test examples")

    return datasets


def create_sample_data(output_dir: str | Path) -> None:
    """
    Create sample data files for testing the pipeline.

    Args:
        output_dir: Directory to create sample files in
    """
    import json

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Sample example 1
    example1 = {
        "id": "001",
        "input": "Zutaten: Wasser, Zucker, Säuerungsmittel: Zitronensäure, Aroma.",
        "expected": {
            "ingredients": [
                {"name": "Wasser", "raw_text": "Wasser", "percentage": None, "ingredients": []},
                {"name": "Zucker", "raw_text": "Zucker", "percentage": None, "ingredients": []},
                {
                    "name": "Säuerungsmittel",
                    "raw_text": "Säuerungsmittel",
                    "percentage": None,
                    "ingredients": [
                        {
                            "name": "Zitronensäure",
                            "raw_text": "Zitronensäure",
                            "percentage": None,
                            "ingredients": [],
                        }
                    ],
                },
                {"name": "Aroma", "raw_text": "Aroma", "percentage": None, "ingredients": []},
            ]
        },
    }

    # Sample example 2
    example2 = {
        "id": "002",
        "input": "Zutaten: Weizenmehl 60%, Butter (MILCH), Salz.",
        "expected": {
            "ingredients": [
                {
                    "name": "Weizenmehl",
                    "raw_text": "Weizenmehl 60%",
                    "percentage": "60%",
                    "ingredients": [],
                },
                {"name": "Butter", "raw_text": "Butter", "percentage": None, "ingredients": []},
                {"name": "Salz", "raw_text": "Salz", "percentage": None, "ingredients": []},
            ]
        },
    }

    # Write example files
    for example in [example1, example2]:
        file_path = output_dir / f"{example['id']}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(example, f, ensure_ascii=False, indent=2)

    # Create split files
    with open(output_dir / "train.txt", "w") as f:
        f.write("001\n")

    with open(output_dir / "val.txt", "w") as f:
        f.write("002\n")

    with open(output_dir / "test.txt", "w") as f:
        f.write("002\n")

    print(f"Created sample data in {output_dir}")
