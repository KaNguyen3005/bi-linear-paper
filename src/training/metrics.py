import time
from typing import Dict, Any
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Computes Accuracy, Macro-Precision, Macro-Recall, Macro-F1,
    and per-class metrics (neg=0, neu=1, pos=2) with zero_division=0.
    """
    acc = float(accuracy_score(y_true, y_pred))
    p_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    r_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # Per-class scores
    p_per_class = precision_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0).tolist()
    r_per_class = recall_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0).tolist()
    f1_per_class = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0).tolist()

    return {
        "accuracy": acc,
        "macro_precision": p_macro,
        "macro_recall": r_macro,
        "macro_f1": f1_macro,
        "per_class": {
            "negative": {
                "precision": float(p_per_class[0]),
                "recall": float(r_per_class[0]),
                "f1": float(f1_per_class[0])
            },
            "neutral": {
                "precision": float(p_per_class[1]),
                "recall": float(r_per_class[1]),
                "f1": float(f1_per_class[1])
            },
            "positive": {
                "precision": float(p_per_class[2]),
                "recall": float(r_per_class[2]),
                "f1": float(f1_per_class[2])
            }
        },
        "f1_neg": float(f1_per_class[0]),
        "f1_neu": float(f1_per_class[1]),
        "f1_pos": float(f1_per_class[2]),
        "precision_neu": float(p_per_class[1]),
        "recall_neu": float(r_per_class[1])
    }

class BenchmarkTimer:
    """
    High-resolution timer with CUDA synchronization support.
    """
    def __init__(self, device: torch.device):
        self.device = device
        self.is_cuda = device.type == "cuda" and torch.cuda.is_available()
        self.start_time: float = 0.0

    def sync(self) -> None:
        if self.is_cuda:
            torch.cuda.synchronize(self.device)

    def start(self) -> None:
        self.sync()
        self.start_time = time.perf_counter()

    def stop(self) -> float:
        self.sync()
        return time.perf_counter() - self.start_time
