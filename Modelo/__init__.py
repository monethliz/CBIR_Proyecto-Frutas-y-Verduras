"""Capa Modelo del sistema CBIR Clasificador de Frutas y Verduras."""

from .cbir_index import CBIRIndex, MatchItem, RetrievalResult
from .cbir_model import FruitVegCBIRModel, load_checkpoint, save_checkpoint
from .dataset import FruitVegDataset, get_eval_transform, get_train_transform, resolve_split_dirs
from .eda import (
    find_most_similar_pairs,
    inspect_dataset,
    inspect_split,
    save_eda_plots,
    suggest_distinct_subset,
)
from .trainer import CBIRTrainer, TrainingConfig

__all__ = [
    "CBIRIndex",
    "CBIRTrainer",
    "FruitVegCBIRModel",
    "FruitVegDataset",
    "MatchItem",
    "RetrievalResult",
    "TrainingConfig",
    "find_most_similar_pairs",
    "get_eval_transform",
    "get_train_transform",
    "inspect_dataset",
    "inspect_split",
    "load_checkpoint",
    "resolve_split_dirs",
    "save_checkpoint",
    "save_eda_plots",
    "suggest_distinct_subset",
]
