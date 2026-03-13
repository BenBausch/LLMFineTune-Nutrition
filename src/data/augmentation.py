"""Data augmentation utilities for small ingredient datasets."""

import random
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AugmentationConfig:
    """Configuration for data augmentation."""

    enabled: bool = True
    num_augmented_copies: int = 2
    whitespace_variation: bool = True
    footnote_marker_variation: bool = True
    percentage_format_variation: bool = True
    punctuation_variation: bool = True

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> "AugmentationConfig":
        """Create config from dictionary."""
        return cls(
            enabled=config.get("enabled", True),
            num_augmented_copies=config.get("num_augmented_copies", 2),
            whitespace_variation=config.get("whitespace_variation", True),
            footnote_marker_variation=config.get("footnote_marker_variation", True),
            percentage_format_variation=config.get("percentage_format_variation", True),
            punctuation_variation=config.get("punctuation_variation", True),
        )


# Footnote marker mappings
FOOTNOTE_MARKERS = ["*", "**", "***", "¹", "²", "³", "†", "‡"]


def _vary_whitespace(text: str) -> str:
    """Add or remove whitespace around punctuation."""
    variations = [
        # Add space after comma
        (r",(?!\s)", ", "),
        # Remove space after comma
        (r",\s+", ","),
        # Add space before parenthesis
        (r"(?<!\s)\(", " ("),
        # Remove space before parenthesis
        (r"\s+\(", "("),
        # Add space after closing parenthesis
        (r"\)(?!\s|,|;|\.)", ") "),
        # Normalize multiple spaces to one
        (r"\s{2,}", " "),
    ]

    # Pick a random variation to apply
    if variations:
        pattern, replacement = random.choice(variations)
        text = re.sub(pattern, replacement, text)

    return text


def _vary_footnote_markers(text: str) -> str:
    """Swap footnote markers with alternatives."""
    # Find all footnote markers in the text
    for marker in FOOTNOTE_MARKERS:
        if marker in text:
            # Pick a different marker
            alternatives = [m for m in FOOTNOTE_MARKERS if m != marker]
            if alternatives:
                new_marker = random.choice(alternatives)
                # Only replace some occurrences (50% chance each)
                positions = [m.start() for m in re.finditer(re.escape(marker), text)]
                for pos in reversed(positions):
                    if random.random() < 0.5:
                        text = text[:pos] + new_marker + text[pos + len(marker) :]
            break  # Only process one type of marker per call

    return text


def _vary_percentage_format(text: str) -> str:
    """Vary percentage formatting."""
    # Match percentages like "10%", "10,5%", "10.5%", "10 %"
    percentage_pattern = r"(\d+(?:[,\.]\d+)?)\s*%"

    def replace_percentage(match: re.Match) -> str:
        number = match.group(1)
        formats = [
            f"{number}%",  # No space
            f"{number} %",  # Space before %
            f"{number}%",  # Compact
        ]
        # Also vary decimal separator if present
        if "," in number:
            formats.append(f"{number.replace(',', '.')}%")
        elif "." in number:
            formats.append(f"{number.replace('.', ',')}%")

        return random.choice(formats)

    return re.sub(percentage_pattern, replace_percentage, text)


def _vary_punctuation(text: str) -> str:
    """Vary punctuation (semicolons vs periods at section boundaries)."""
    # Sometimes swap ; with . at section boundaries (carefully)
    # Only do this rarely and at clear boundaries
    if random.random() < 0.2:
        # Replace some semicolons with periods (only if followed by space and capital)
        text = re.sub(r";\s+([A-ZÄÖÜ])", r". \1", text, count=1)

    return text


def augment_input(
    text: str,
    config: AugmentationConfig,
) -> str:
    """
    Apply augmentation to an input ingredient string.

    Args:
        text: The original ingredient string
        config: Augmentation configuration

    Returns:
        Augmented ingredient string
    """
    augmented = text

    if config.whitespace_variation and random.random() < 0.7:
        augmented = _vary_whitespace(augmented)

    if config.footnote_marker_variation and random.random() < 0.5:
        augmented = _vary_footnote_markers(augmented)

    if config.percentage_format_variation and random.random() < 0.5:
        augmented = _vary_percentage_format(augmented)

    if config.punctuation_variation and random.random() < 0.3:
        augmented = _vary_punctuation(augmented)

    return augmented


def augment_example(
    example: dict[str, Any],
    config: AugmentationConfig,
) -> dict[str, Any]:
    """
    Augment a single training example.

    Note: We only augment the input, NOT the expected output.
    The output (expected JSON) should remain the same since the
    semantic meaning hasn't changed.

    Args:
        example: Dict with 'id', 'input', 'expected' keys
        config: Augmentation configuration

    Returns:
        New example dict with augmented input
    """
    augmented_input = augment_input(example["input"], config)

    return {
        "id": f"{example['id']}_aug",
        "input": augmented_input,
        "expected": example["expected"],  # Keep the same expected output
    }


def generate_augmented_examples(
    examples: list[dict[str, Any]],
    config: AugmentationConfig,
) -> list[dict[str, Any]]:
    """
    Generate augmented copies of training examples.

    Args:
        examples: List of original examples
        config: Augmentation configuration

    Returns:
        List containing original examples plus augmented copies
    """
    if not config.enabled:
        return examples

    all_examples = list(examples)  # Start with originals

    for example in examples:
        for i in range(config.num_augmented_copies):
            augmented = augment_example(example, config)
            augmented["id"] = f"{example['id']}_aug{i + 1}"
            all_examples.append(augmented)

    return all_examples
