# tests/test_metrics.py
import pytest
import numpy as np
import torch
import time
from src.training.metrics import compute_classification_metrics, BenchmarkTimer

def test_compute_classification_metrics_exact():
    # 3 classes: 0, 1, 2
    # y_true: [0, 0, 1, 1, 2, 2]
    # y_pred: [0, 1, 1, 1, 2, 0]
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    # Accuracy: 4/6 = 0.666666...
    # Class 0: TP=1, FP=1 (pred 0 at idx 5 is true 2), FN=1 (pred 1 at idx 1 is true 0). P=1/2, R=1/2, F1=0.5
    # Class 1: TP=2, FP=1 (pred 1 at idx 1 is true 0), FN=0. P=2/3, R=2/2=1.0, F1=0.8
    # Class 2: TP=1, FP=0, FN=1. P=1/1=1.0, R=1/2=0.5, F1=2/3=0.66666...
    # Macro-P: (0.5 + 2/3 + 1.0) / 3 = 0.722222
    # Macro-R: (0.5 + 1.0 + 0.5) / 3 = 0.666667
    metrics = compute_classification_metrics(y_true, y_pred)
    assert pytest.approx(metrics["accuracy"], 1e-4) == 4 / 6
    assert pytest.approx(metrics["macro_precision"], 1e-4) == (0.5 + 2/3 + 1.0) / 3
    assert pytest.approx(metrics["macro_recall"], 1e-4) == (0.5 + 1.0 + 0.5) / 3
    assert "macro_f1" in metrics

def test_compute_classification_metrics_zero_division():
    # Class 2 never predicted
    y_true = np.array([0, 1, 2])
    y_pred = np.array([0, 1, 1])
    metrics = compute_classification_metrics(y_true, y_pred)
    assert 0.0 <= metrics["macro_precision"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0

def test_benchmark_timer():
    device = torch.device("cpu")
    timer = BenchmarkTimer(device=device)
    timer.start()
    time.sleep(0.05)
    elapsed = timer.stop()
    assert 0.04 <= elapsed <= 0.2
