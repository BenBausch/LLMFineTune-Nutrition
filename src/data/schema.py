"""JSON Schema definition and validation for ingredient extraction output."""

import json
from typing import Any

from jsonschema import Draft7Validator, ValidationError

# JSON Schema for ingredient extraction output
# Matches the schema from assets/schema-with-example.txt
INGREDIENTS_SCHEMA: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "additionalProperties": False,
    "required": ["ingredients"],
    "properties": {
        "ingredients": {
            "type": ["array", "null"],
            "description": "A German ingredients list with ingredients that may be nested. "
            "Only actual ingredients belong here; exclude headers like 'Zutaten:' "
            "and any non-ingredient statements.",
            "items": {"$ref": "#/definitions/Ingredient"},
        }
    },
    "definitions": {
        "Ingredient": {
            "type": "object",
            "additionalProperties": False,
            "required": ["name", "raw_text", "percentage", "ingredients"],
            "properties": {
                "name": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Cleaned ingredient name (can be a functional additive class "
                    "like 'Emulgator' or a normal ingredient). Keep nutritionally relevant "
                    "qualifiers but remove non-ingredient wording. Exclude bracketed content "
                    "from name only when it clearly represents sub-ingredients or composition "
                    "details already captured in children.",
                },
                "raw_text": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Exact source fragment for this ingredient.",
                },
                "percentage": {
                    "type": ["string", "null"],
                    "description": "Percentage of ingredient if provided. Preserve qualifiers "
                    "and comparison operators as part of the percentage string.",
                },
                "ingredients": {
                    "type": "array",
                    "description": "Array of sub-ingredients ONLY if clearly a true ingredient list.",
                    "items": {"$ref": "#/definitions/Ingredient"},
                },
            },
        }
    },
}

# Create a validator instance
_validator = Draft7Validator(INGREDIENTS_SCHEMA)


def validate_ingredients_json(data: dict[str, Any]) -> tuple[bool, list[str]]:
    """
    Validate ingredient extraction output against the schema.

    Args:
        data: The JSON object to validate

    Returns:
        Tuple of (is_valid, list of error messages)
    """
    errors = list(_validator.iter_errors(data))

    if not errors:
        return True, []

    error_messages = []
    for error in errors:
        path = " -> ".join(str(p) for p in error.absolute_path) if error.absolute_path else "root"
        error_messages.append(f"{path}: {error.message}")

    return False, error_messages


def parse_and_validate(json_string: str) -> tuple[bool, dict[str, Any] | None, list[str]]:
    """
    Parse a JSON string and validate it against the schema.

    Args:
        json_string: The JSON string to parse and validate

    Returns:
        Tuple of (is_valid, parsed_data or None, list of error messages)
    """
    # Try to parse JSON
    try:
        data = json.loads(json_string)
    except json.JSONDecodeError as e:
        return False, None, [f"JSON parse error: {e}"]

    # Validate against schema
    is_valid, errors = validate_ingredients_json(data)

    return is_valid, data if is_valid else None, errors


def count_ingredients(data: dict[str, Any]) -> int:
    """
    Count total number of ingredients (including nested) in the output.

    Args:
        data: The validated ingredient JSON

    Returns:
        Total count of ingredients at all nesting levels
    """
    if not data.get("ingredients"):
        return 0

    def count_recursive(ingredients: list[dict]) -> int:
        total = 0
        for ing in ingredients:
            total += 1
            if ing.get("ingredients"):
                total += count_recursive(ing["ingredients"])
        return total

    return count_recursive(data["ingredients"])


def get_max_nesting_depth(data: dict[str, Any]) -> int:
    """
    Get the maximum nesting depth of ingredients.

    Args:
        data: The validated ingredient JSON

    Returns:
        Maximum nesting depth (0 if no ingredients, 1 for flat list, etc.)
    """
    if not data.get("ingredients"):
        return 0

    def depth_recursive(ingredients: list[dict], current_depth: int) -> int:
        max_depth = current_depth
        for ing in ingredients:
            if ing.get("ingredients"):
                child_depth = depth_recursive(ing["ingredients"], current_depth + 1)
                max_depth = max(max_depth, child_depth)
        return max_depth

    return depth_recursive(data["ingredients"], 1)


def extract_all_ingredient_names(data: dict[str, Any]) -> list[str]:
    """
    Extract all ingredient names from the output (flattened).

    Args:
        data: The validated ingredient JSON

    Returns:
        List of all ingredient names
    """
    if not data.get("ingredients"):
        return []

    names = []

    def extract_recursive(ingredients: list[dict]) -> None:
        for ing in ingredients:
            if ing.get("name"):
                names.append(ing["name"])
            if ing.get("ingredients"):
                extract_recursive(ing["ingredients"])

    extract_recursive(data["ingredients"])
    return names


def extract_percentages(data: dict[str, Any]) -> dict[str, str | None]:
    """
    Extract all percentages mapped to ingredient names.

    Args:
        data: The validated ingredient JSON

    Returns:
        Dict mapping ingredient names to their percentages (or None)
    """
    if not data.get("ingredients"):
        return {}

    percentages = {}

    def extract_recursive(ingredients: list[dict]) -> None:
        for ing in ingredients:
            name = ing.get("name", "")
            percentages[name] = ing.get("percentage")
            if ing.get("ingredients"):
                extract_recursive(ing["ingredients"])

    extract_recursive(data["ingredients"])
    return percentages
