import time
from typing import Dict
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes Accuracy, Macro-Precision, Macro-Recall, and Macro-F1 with zero_division=0.
    """
    acc = float(accuracy_score(y_true, y_pred))
    p_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    r_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    return {
        "accuracy": acc,
        "macro_precision": p_macro,
        "macro_recall": r_macro,
        "macro_f1": f1_macro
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
