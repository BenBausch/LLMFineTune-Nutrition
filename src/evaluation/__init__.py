"""Evaluation module for ingredient extraction."""

from .metrics import compute_metrics, IngredientMetrics
from .evaluate import evaluate_model, evaluate_predictions

__all__ = [
    "compute_metrics",
    "IngredientMetrics",
    "evaluate_model",
    "evaluate_predictions",
]
