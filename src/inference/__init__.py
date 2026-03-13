"""Inference module for ingredient extraction."""

from .predict import IngredientExtractor, predict_single, predict_batch

__all__ = [
    "IngredientExtractor",
    "predict_single",
    "predict_batch",
]
