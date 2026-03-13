"""Data preprocessing and formatting for training."""

import json
import re
from pathlib import Path
from typing import Any

# System prompt v3 (from assets/schema-with-example.txt)
SYSTEM_PROMPT_V3 = """You convert German ingredient label strings into a JSON object following the provided schema.
Return ONLY the JSON object.

## Primary objective (strict priority)
1) Extract ALL true ingredients in correct order.
2) Build correct nesting only where explicitly supported by text.
3) Attach percentages only when unambiguous.
4) For every ingredient, set raw_text to the exact source fragment.

If rules conflict, apply this precedence:
1) Hard constraints
2) Scope/state rules
3) Pattern rules (A/B/C)
4) Connector rules
5) Name cleanup

## Hard constraints
- Output must match schema exactly.
- No invented wrapper/container nodes unless explicitly stated by text.
- Do NOT create a synthetic root wrapper around top-level ingredients.
- Comma/semicolon items are siblings by default.
- Never create linked-list nesting from siblings (A->B->C) unless explicit scope is still open.
- Never duplicate a parent inside its own children unless explicit text requires that structure.

## Ingredient section
- Parse the ingredient section after labels like "Zutaten:"/"Ingredients:".
- If multiple sections exist, parse only the ingredient section.

## Name and raw_text
- name: cleaned ingredient name, keep nutritionally relevant descriptors.
- Remove only pure footnote markers from name (e.g., *, **, 1).
- raw_text: shortest exact contiguous source fragment for this ingredient.
- raw_text must preserve original casing/spelling/diacritics/punctuation from source.
- If percentage/processing is directly attached to the ingredient token, include it in raw_text.

## Default parse state
- Start at TOP-LEVEL sibling mode.
- Open child scope ONLY via explicit patterns A/B/C.
- When a scope ends, immediately return to parent level.
- Outside active explicit scope, each comma/semicolon token starts a new sibling.

## Strong scope reset rules
- After ';', '.', or line break: close all non-bracket scopes and return to TOP-LEVEL.
- After closing ')' or ']': return to parent level of that bracket scope.
- If uncertain whether scope continues: close scope.

## Pattern A: bracketed local composition
Form: "X (a, b, c)", "X [a, b, c]".
- Treat bracket content as local children of X only when content is true composition.
- Scope is local: after closing bracket, return to previous level.

Special A-cases:
- A0 standalone bracket token with no parent -> not an ingredient.
- A1 allergen/trace/hint bracket text (contains terms like "enthaelt", "kann Spuren", "Allergen", "may contain") -> not child ingredients.
- A2 traceability/species/origin/catch/farming metadata in brackets -> not child ingredients.
- A3 single-token bracket text (e.g., "(MILCH)"):
  - default: NOT a child ingredient.
  - exception: Pattern B functional class context.

## Pattern B: additive functional class
Applies only when left side is an additive class (e.g., Emulgator, Konservierungsstoff, Farbstoff, Saeuerungsmittel, Saeureregulator, Verdickungsmittel, Antioxidationsmittel, Stabilisator, Geliermittel, Trennmittel, Schaumverhueter).

Forms:
- "Class (substance(s))"
- "Class: substance(s)"
- "Class substance" (only if clearly exactly one substance)

Rule:
- Keep class as parent ingredient.
- Nest substances under ingredients.

Boundary anti-absorption:
- For "Class: ..." default absorb exactly ONE following substance.
- Absorb more than one only if every absorbed token is clearly additive-substance taxonomy of same class family.
- At first plausible normal food ingredient, stop and return to sibling mode.
- If uncertain, stop early.

## Pattern C: labeled component blocks
Form: "X:" or "X (..%):" followed by a list.
- Create X as parent ingredient (with percentage if explicit).
- Immediately following items belong to X.ingredients until strong boundary.
- A later "Y:" is nested under X only with explicit continuity.
- After ';' / '.' / line break, default next header is TOP-LEVEL.

## Special anchored phrase rule
- Phrases like "enthaelt <= 2% von:" or "contains <= 2% of:" open a NEW top-level component parent.
- Children belong only to that phrase scope until next strong boundary.

## Connector rules (und/oder/sowie/mit)
- Decide locally; connector does not auto-extend scope to next comma items.
- Default split when both sides are clearly standalone ingredients.
- Keep as one phrase when split would lose meaning (e.g., "Kraeuter und Gewuerze", "Obst und Gemuese").
- For "und/oder" between nouns without explicit grouping, default keep-as-one phrase.
- Shared percentage applies to combined phrase only; never invent distribution.

## Percentages
- Attach percentage to the ingredient it clearly modifies.
- If ambiguous, omit percentage.
- Keep qualifiers/operators in string form (e.g., ca., ~, <=, >=, <, >, min., max.).
- If only percentage in brackets directly follows an ingredient name, treat it as that ingredient percentage.

## Final self-check before output
1) Any sibling chain accidentally nested? If yes, flatten.
2) Did all scopes close at separators and bracket ends?
3) Any A3 single-token bracket wrongly absorbed as child?
4) Does each ingredient have exact-source raw_text fragment?
5) Is top-level ingredient order preserved exactly as in source?"""

# Shorter system prompt v2 (from assets/prompt.txt) - kept for reference
SYSTEM_PROMPT_V2 = """You convert German ingredient label strings into a JSON object following the provided schema.
Return ONLY the JSON object.

1) Extract ALL actual ingredients in correct order, without inventing structure that is not clearly expressed.
2) Keep correct nesting where it is clearly expressed by the text.
3) Attach percentages to the correct ingredient where unambiguous."""


def get_system_prompt(version: str = "v3") -> str:
    """
    Get the system prompt for training.

    Args:
        version: "v2" or "v3"

    Returns:
        System prompt string
    """
    if version == "v2":
        return SYSTEM_PROMPT_V2
    return SYSTEM_PROMPT_V3


def load_example(file_path: Path) -> dict[str, Any]:
    """
    Load a single example from a JSON file.

    Args:
        file_path: Path to the JSON file

    Returns:
        Dict with 'id', 'input', 'expected' keys
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Validate required keys
    required_keys = {"id", "input", "expected"}
    if not required_keys.issubset(data.keys()):
        missing = required_keys - set(data.keys())
        raise ValueError(f"Missing required keys in {file_path}: {missing}")

    return data


def load_split_ids(split_file: Path) -> list[str]:
    """
    Load example IDs from a split file.

    Args:
        split_file: Path to the split file (train.txt, val.txt, or test.txt)

    Returns:
        List of example IDs
    """
    with open(split_file, "r", encoding="utf-8") as f:
        ids = [line.strip() for line in f if line.strip()]
    return ids


def load_examples_from_split(
    data_dir: Path,
    split_file: str,
) -> list[dict[str, Any]]:
    """
    Load all examples for a given split.

    Args:
        data_dir: Directory containing the data files
        split_file: Name of the split file (e.g., "train.txt")

    Returns:
        List of example dicts
    """
    data_dir = Path(data_dir)
    split_path = data_dir / split_file

    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    ids = load_split_ids(split_path)
    examples = []

    for example_id in ids:
        # Try with .json extension
        json_file = data_dir / f"{example_id}.json"
        if not json_file.exists():
            raise FileNotFoundError(f"Example file not found: {json_file}")

        example = load_example(json_file)
        examples.append(example)

    return examples


def format_for_training(
    example: dict[str, Any],
    system_prompt: str,
) -> dict[str, list[dict[str, str]]]:
    """
    Format an example for training with chat template.

    Args:
        example: Dict with 'id', 'input', 'expected' keys
        system_prompt: The system prompt to use

    Returns:
        Dict with 'messages' key containing the conversation
    """
    # Convert expected output to JSON string
    expected_json = json.dumps(example["expected"], ensure_ascii=False, indent=2)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example["input"]},
        {"role": "assistant", "content": expected_json},
    ]

    return {"messages": messages}


def format_for_inference(
    input_text: str,
    system_prompt: str,
) -> list[dict[str, str]]:
    """
    Format input for inference (without assistant response).

    Args:
        input_text: The ingredient string to process
        system_prompt: The system prompt to use

    Returns:
        List of message dicts for the model
    """
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": input_text},
    ]


def clean_ingredient_input(text: str) -> str:
    """
    Clean and normalize an ingredient input string.

    Args:
        text: Raw ingredient string

    Returns:
        Cleaned ingredient string
    """
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    # Normalize quotes
    text = text.replace(""", '"').replace(""", '"')
    text = text.replace("'", "'").replace("'", "'")

    return text


def prepare_training_data(
    data_dir: Path,
    split: str,
    system_prompt: str,
    augmentation_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Prepare training data for a specific split.

    Args:
        data_dir: Directory containing the data files
        split: "train", "val", or "test"
        system_prompt: System prompt to use
        augmentation_config: Optional augmentation configuration

    Returns:
        List of formatted training examples
    """
    from .augmentation import AugmentationConfig, generate_augmented_examples

    split_file = f"{split}.txt"
    examples = load_examples_from_split(data_dir, split_file)

    # Apply augmentation to training data only
    if split == "train" and augmentation_config:
        aug_config = AugmentationConfig.from_dict(augmentation_config)
        examples = generate_augmented_examples(examples, aug_config)

    # Format for training
    formatted = []
    for example in examples:
        formatted_example = format_for_training(example, system_prompt)
        formatted_example["id"] = example["id"]
        formatted.append(formatted_example)

    return formatted
