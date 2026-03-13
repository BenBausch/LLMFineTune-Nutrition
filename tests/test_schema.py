"""Tests for JSON schema validation."""

import pytest
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.schema import (
    validate_ingredients_json,
    parse_and_validate,
    count_ingredients,
    get_max_nesting_depth,
    extract_all_ingredient_names,
)


class TestSchemaValidation:
    """Tests for schema validation functions."""

    def test_valid_simple_ingredients(self):
        """Test validation of simple ingredient list."""
        data = {
            "ingredients": [
                {"name": "Wasser", "raw_text": "Wasser", "percentage": None, "ingredients": []},
                {"name": "Zucker", "raw_text": "Zucker", "percentage": "10%", "ingredients": []},
            ]
        }
        is_valid, errors = validate_ingredients_json(data)
        assert is_valid, f"Validation failed: {errors}"

    def test_valid_nested_ingredients(self):
        """Test validation of nested ingredient list."""
        data = {
            "ingredients": [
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
                }
            ]
        }
        is_valid, errors = validate_ingredients_json(data)
        assert is_valid, f"Validation failed: {errors}"

    def test_invalid_missing_required_field(self):
        """Test that missing required fields are caught."""
        data = {
            "ingredients": [
                {"name": "Wasser", "raw_text": "Wasser"}  # Missing percentage and ingredients
            ]
        }
        is_valid, errors = validate_ingredients_json(data)
        assert not is_valid
        assert len(errors) > 0

    def test_invalid_empty_name(self):
        """Test that empty names are rejected."""
        data = {
            "ingredients": [{"name": "", "raw_text": "test", "percentage": None, "ingredients": []}]
        }
        is_valid, errors = validate_ingredients_json(data)
        assert not is_valid

    def test_null_ingredients_list(self):
        """Test that null ingredients list is valid."""
        data = {"ingredients": None}
        is_valid, errors = validate_ingredients_json(data)
        assert is_valid


class TestParseAndValidate:
    """Tests for combined parsing and validation."""

    def test_valid_json_string(self):
        """Test parsing valid JSON string."""
        json_str = '{"ingredients": []}'
        is_valid, data, errors = parse_and_validate(json_str)
        assert is_valid
        assert data == {"ingredients": []}
        assert len(errors) == 0

    def test_invalid_json_syntax(self):
        """Test handling of invalid JSON syntax."""
        json_str = '{"ingredients": [}'  # Missing closing bracket
        is_valid, data, errors = parse_and_validate(json_str)
        assert not is_valid
        assert data is None
        assert "JSON parse error" in errors[0]


class TestIngredientCounting:
    """Tests for ingredient counting functions."""

    def test_count_flat_ingredients(self):
        """Test counting flat ingredient list."""
        data = {
            "ingredients": [
                {"name": "A", "raw_text": "A", "percentage": None, "ingredients": []},
                {"name": "B", "raw_text": "B", "percentage": None, "ingredients": []},
                {"name": "C", "raw_text": "C", "percentage": None, "ingredients": []},
            ]
        }
        assert count_ingredients(data) == 3

    def test_count_nested_ingredients(self):
        """Test counting nested ingredients."""
        data = {
            "ingredients": [
                {
                    "name": "Parent",
                    "raw_text": "Parent",
                    "percentage": None,
                    "ingredients": [
                        {
                            "name": "Child1",
                            "raw_text": "Child1",
                            "percentage": None,
                            "ingredients": [],
                        },
                        {
                            "name": "Child2",
                            "raw_text": "Child2",
                            "percentage": None,
                            "ingredients": [],
                        },
                    ],
                }
            ]
        }
        assert count_ingredients(data) == 3  # 1 parent + 2 children

    def test_count_empty_ingredients(self):
        """Test counting empty list."""
        data = {"ingredients": []}
        assert count_ingredients(data) == 0

    def test_count_null_ingredients(self):
        """Test counting null ingredients."""
        data = {"ingredients": None}
        assert count_ingredients(data) == 0


class TestNestingDepth:
    """Tests for nesting depth calculation."""

    def test_flat_list_depth(self):
        """Test depth of flat list."""
        data = {
            "ingredients": [
                {"name": "A", "raw_text": "A", "percentage": None, "ingredients": []},
            ]
        }
        assert get_max_nesting_depth(data) == 1

    def test_nested_depth(self):
        """Test depth of nested list."""
        data = {
            "ingredients": [
                {
                    "name": "L1",
                    "raw_text": "L1",
                    "percentage": None,
                    "ingredients": [
                        {
                            "name": "L2",
                            "raw_text": "L2",
                            "percentage": None,
                            "ingredients": [
                                {
                                    "name": "L3",
                                    "raw_text": "L3",
                                    "percentage": None,
                                    "ingredients": [],
                                },
                            ],
                        }
                    ],
                }
            ]
        }
        assert get_max_nesting_depth(data) == 3

    def test_empty_depth(self):
        """Test depth of empty list."""
        data = {"ingredients": []}
        assert get_max_nesting_depth(data) == 0


class TestNameExtraction:
    """Tests for ingredient name extraction."""

    def test_extract_flat_names(self):
        """Test extracting names from flat list."""
        data = {
            "ingredients": [
                {"name": "Wasser", "raw_text": "Wasser", "percentage": None, "ingredients": []},
                {"name": "Zucker", "raw_text": "Zucker", "percentage": None, "ingredients": []},
            ]
        }
        names = extract_all_ingredient_names(data)
        assert names == ["Wasser", "Zucker"]

    def test_extract_nested_names(self):
        """Test extracting names from nested list."""
        data = {
            "ingredients": [
                {
                    "name": "Parent",
                    "raw_text": "Parent",
                    "percentage": None,
                    "ingredients": [
                        {
                            "name": "Child",
                            "raw_text": "Child",
                            "percentage": None,
                            "ingredients": [],
                        },
                    ],
                }
            ]
        }
        names = extract_all_ingredient_names(data)
        assert "Parent" in names
        assert "Child" in names


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
