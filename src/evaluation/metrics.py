"""Evaluation metrics for ingredient extraction."""

import json
from dataclasses import dataclass, field
from typing import Any

from ..data.schema import (
    parse_and_validate,
    extract_all_ingredient_names,
    extract_percentages,
    get_max_nesting_depth,
)


@dataclass
class IngredientMetrics:
    """Container for all evaluation metrics."""

    # Basic metrics
    total_examples: int = 0
    json_valid_count: int = 0
    schema_valid_count: int = 0
    exact_match_count: int = 0

    # Computed rates
    json_valid_rate: float = 0.0
    schema_valid_rate: float = 0.0
    exact_match_rate: float = 0.0

    # Ingredient-level metrics
    ingredient_precision: float = 0.0
    ingredient_recall: float = 0.0
    ingredient_f1: float = 0.0

    # Nesting metrics
    nesting_accuracy: float = 0.0
    avg_depth_difference: float = 0.0

    # Percentage metrics
    percentage_accuracy: float = 0.0

    # Error tracking
    parse_errors: list[str] = field(default_factory=list)
    schema_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "total_examples": self.total_examples,
            "json_valid_rate": self.json_valid_rate,
            "schema_valid_rate": self.schema_valid_rate,
            "exact_match_rate": self.exact_match_rate,
            "ingredient_precision": self.ingredient_precision,
            "ingredient_recall": self.ingredient_recall,
            "ingredient_f1": self.ingredient_f1,
            "nesting_accuracy": self.nesting_accuracy,
            "percentage_accuracy": self.percentage_accuracy,
        }


def normalize_ingredient_name(name: str) -> str:
    """
    Normalize an ingredient name for comparison.

    Args:
        name: Ingredient name

    Returns:
        Normalized name
    """
    # Lowercase
    name = name.lower()
    # Remove extra whitespace
    name = " ".join(name.split())
    # Remove footnote markers
    for marker in ["*", "**", "***", "¹", "²", "³", "†", "‡"]:
        name = name.replace(marker, "")
    return name.strip()


def compute_ingredient_f1(
    predicted_names: list[str],
    expected_names: list[str],
) -> tuple[float, float, float]:
    """
    Compute precision, recall, and F1 for ingredient names.

    Args:
        predicted_names: List of predicted ingredient names
        expected_names: List of expected ingredient names

    Returns:
        Tuple of (precision, recall, f1)
    """
    # Normalize names
    pred_normalized = set(normalize_ingredient_name(n) for n in predicted_names)
    exp_normalized = set(normalize_ingredient_name(n) for n in expected_names)

    if not pred_normalized and not exp_normalized:
        return 1.0, 1.0, 1.0

    if not pred_normalized:
        return 0.0, 0.0, 0.0

    if not exp_normalized:
        return 0.0, 0.0, 0.0

    # True positives
    tp = len(pred_normalized & exp_normalized)

    # Precision: TP / (TP + FP)
    precision = tp / len(pred_normalized) if pred_normalized else 0.0

    # Recall: TP / (TP + FN)
    recall = tp / len(exp_normalized) if exp_normalized else 0.0

    # F1
    if precision + recall > 0:
        f1 = 2 * (precision * recall) / (precision + recall)
    else:
        f1 = 0.0

    return precision, recall, f1


def compute_nesting_similarity(
    predicted: dict[str, Any],
    expected: dict[str, Any],
) -> float:
    """
    Compute similarity of nesting structure.

    Compares the nesting depth and parent-child relationships.

    Args:
        predicted: Predicted JSON output
        expected: Expected JSON output

    Returns:
        Similarity score between 0 and 1
    """
    pred_depth = get_max_nesting_depth(predicted)
    exp_depth = get_max_nesting_depth(expected)

    # Simple depth comparison
    if pred_depth == exp_depth:
        return 1.0

    # Calculate similarity based on depth difference
    max_depth = max(pred_depth, exp_depth, 1)
    diff = abs(pred_depth - exp_depth)
    similarity = 1.0 - (diff / max_depth)

    return max(0.0, similarity)


def compute_percentage_accuracy(
    predicted: dict[str, Any],
    expected: dict[str, Any],
) -> float:
    """
    Compute accuracy of percentage assignments.

    Args:
        predicted: Predicted JSON output
        expected: Expected JSON output

    Returns:
        Accuracy score between 0 and 1
    """
    pred_percentages = extract_percentages(predicted)
    exp_percentages = extract_percentages(expected)

    if not exp_percentages:
        # No percentages expected
        if not pred_percentages or all(v is None for v in pred_percentages.values()):
            return 1.0
        return 0.5  # Partial credit for no false positives

    # Compare percentages for matching ingredients
    correct = 0
    total = 0

    for name, exp_pct in exp_percentages.items():
        normalized = normalize_ingredient_name(name)
        # Find matching predicted ingredient
        for pred_name, pred_pct in pred_percentages.items():
            if normalize_ingredient_name(pred_name) == normalized:
                total += 1
                if pred_pct == exp_pct:
                    correct += 1
                elif pred_pct is not None and exp_pct is not None:
                    # Check if percentages are equivalent (e.g., "10%" vs "10 %")
                    pred_clean = pred_pct.replace(" ", "").replace(",", ".")
                    exp_clean = exp_pct.replace(" ", "").replace(",", ".")
                    if pred_clean == exp_clean:
                        correct += 1
                break

    return correct / total if total > 0 else 1.0


def compute_exact_match(
    predicted: dict[str, Any],
    expected: dict[str, Any],
) -> bool:
    """
    Check if predicted output exactly matches expected.

    Does a normalized comparison accounting for JSON formatting differences.

    Args:
        predicted: Predicted JSON output
        expected: Expected JSON output

    Returns:
        True if exact match
    """
    # Serialize both to canonical JSON for comparison
    pred_str = json.dumps(predicted, sort_keys=True, ensure_ascii=False)
    exp_str = json.dumps(expected, sort_keys=True, ensure_ascii=False)

    return pred_str == exp_str


def compute_metrics(
    predictions: list[str],
    expected_outputs: list[dict[str, Any]],
    input_texts: list[str] | None = None,
) -> IngredientMetrics:
    """
    Compute all metrics for a set of predictions.

    Args:
        predictions: List of predicted JSON strings
        expected_outputs: List of expected JSON dicts
        input_texts: Optional list of input texts (for error reporting)

    Returns:
        IngredientMetrics object with all computed metrics
    """
    metrics = IngredientMetrics()
    metrics.total_examples = len(predictions)

    # Track aggregated metrics
    all_precisions = []
    all_recalls = []
    all_f1s = []
    all_nesting_sims = []
    all_pct_accs = []

    for i, (pred_str, expected) in enumerate(zip(predictions, expected_outputs)):
        # Parse prediction
        is_valid_json, parsed, errors = parse_and_validate(pred_str)

        if errors and "JSON parse error" in errors[0]:
            metrics.parse_errors.append(f"Example {i}: {errors[0]}")
        elif errors:
            metrics.schema_errors.extend([f"Example {i}: {e}" for e in errors])

        # JSON valid?
        try:
            json.loads(pred_str)
            metrics.json_valid_count += 1
            json_parsed = True
        except json.JSONDecodeError:
            json_parsed = False
            continue

        if not json_parsed:
            continue

        parsed = json.loads(pred_str)

        # Schema valid?
        if is_valid_json:
            metrics.schema_valid_count += 1

            # Exact match?
            if compute_exact_match(parsed, expected):
                metrics.exact_match_count += 1

            # Ingredient F1
            pred_names = extract_all_ingredient_names(parsed)
            exp_names = extract_all_ingredient_names(expected)
            precision, recall, f1 = compute_ingredient_f1(pred_names, exp_names)
            all_precisions.append(precision)
            all_recalls.append(recall)
            all_f1s.append(f1)

            # Nesting similarity
            nesting_sim = compute_nesting_similarity(parsed, expected)
            all_nesting_sims.append(nesting_sim)

            # Percentage accuracy
            pct_acc = compute_percentage_accuracy(parsed, expected)
            all_pct_accs.append(pct_acc)

    # Compute rates
    if metrics.total_examples > 0:
        metrics.json_valid_rate = metrics.json_valid_count / metrics.total_examples
        metrics.schema_valid_rate = metrics.schema_valid_count / metrics.total_examples
        metrics.exact_match_rate = metrics.exact_match_count / metrics.total_examples

    # Compute averages
    if all_precisions:
        metrics.ingredient_precision = sum(all_precisions) / len(all_precisions)
    if all_recalls:
        metrics.ingredient_recall = sum(all_recalls) / len(all_recalls)
    if all_f1s:
        metrics.ingredient_f1 = sum(all_f1s) / len(all_f1s)
    if all_nesting_sims:
        metrics.nesting_accuracy = sum(all_nesting_sims) / len(all_nesting_sims)
    if all_pct_accs:
        metrics.percentage_accuracy = sum(all_pct_accs) / len(all_pct_accs)

    return metrics


def print_metrics(metrics: IngredientMetrics) -> None:
    """
    Print metrics in a formatted way.

    Args:
        metrics: IngredientMetrics object
    """
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    print(f"\nTotal examples: {metrics.total_examples}")

    print("\n--- Validity Metrics ---")
    print(f"JSON Valid Rate:   {metrics.json_valid_rate:.1%}")
    print(f"Schema Valid Rate: {metrics.schema_valid_rate:.1%}")
    print(f"Exact Match Rate:  {metrics.exact_match_rate:.1%}")

    print("\n--- Ingredient Metrics ---")
    print(f"Precision: {metrics.ingredient_precision:.3f}")
    print(f"Recall:    {metrics.ingredient_recall:.3f}")
    print(f"F1 Score:  {metrics.ingredient_f1:.3f}")

    print("\n--- Structure Metrics ---")
    print(f"Nesting Accuracy:    {metrics.nesting_accuracy:.1%}")
    print(f"Percentage Accuracy: {metrics.percentage_accuracy:.1%}")

    if metrics.parse_errors:
        print(f"\n--- Parse Errors ({len(metrics.parse_errors)}) ---")
        for error in metrics.parse_errors[:5]:
            print(f"  {error}")
        if len(metrics.parse_errors) > 5:
            print(f"  ... and {len(metrics.parse_errors) - 5} more")

    print("=" * 60 + "\n")
