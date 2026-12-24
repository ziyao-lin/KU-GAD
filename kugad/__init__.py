"""KU-GAD: known-unlabeled graph anomaly detection.

The public components accept ordinary NumPy/SciPy arrays or PyTorch tensors,
so custom datasets do not need to inherit the paper benchmark loader.
"""

from .calibration import build_hop_tokens
from .metrics import evaluate_scores, select_evaluation_population
from .model import (
    KUGAD,
    HopTransformer,
    ResidualMLPProjector,
    TransformerConfig,
    build_model,
    predict_scores,
)
from .training import known_unlabeled_loss, train_model

__all__ = [
    "KUGAD",
    "HopTransformer",
    "ResidualMLPProjector",
    "TransformerConfig",
    "build_hop_tokens",
    "build_model",
    "evaluate_scores",
    "known_unlabeled_loss",
    "predict_scores",
    "select_evaluation_population",
    "train_model",
]
