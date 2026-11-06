# tests/test_trainer.py
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from src.training.trainer import ModelTrainer

class DummyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 3)

    def forward(self, input_ids: torch.Tensor, lengths=None):
        return self.linear(input_ids.float())

def create_dummy_dataloader(num_samples=32, batch_size=8):
    x = torch.randn(num_samples, 10)
    y = torch.randint(0, 3, (num_samples,))
    dataset = TensorDataset(x, y)
    def collate_fn(batch):
        xs = torch.stack([b[0] for b in batch])
        ys = torch.stack([b[1] for b in batch])
        return {"input_ids": xs, "lengths": torch.tensor([10]*len(batch)), "labels": ys}
    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)

def test_trainer_fit_and_checkpoint(tmp_path: Path):
    model = DummyClassifier()
    train_loader = create_dummy_dataloader(16, 8)
    val_loader = create_dummy_dataloader(8, 8)
    test_loader = create_dummy_dataloader(8, 8)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    device = torch.device("cpu")

    trainer = ModelTrainer(
        model=model,
        model_name="dummy",
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=2,
        checkpoint_dir=tmp_path / "checkpoints"
    )

    summary = trainer.fit()
    assert "test_metrics" in summary
    assert "total_train_time" in summary
    assert "latency_ms" in summary
    assert "early_stopped" in summary
    assert "best_epoch" in summary
    assert (tmp_path / "checkpoints" / "dummy_best.pt").exists()

def test_trainer_early_stopping(tmp_path: Path):
    model = DummyClassifier()
    train_loader = create_dummy_dataloader(16, 8)
    val_loader = create_dummy_dataloader(8, 8)
    test_loader = create_dummy_dataloader(8, 8)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    device = torch.device("cpu")

    trainer = ModelTrainer(
        model=model,
        model_name="dummy_es",
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=10,
        patience=1,
        early_stopping_metric="val_loss",
        checkpoint_dir=tmp_path / "checkpoints"
    )

    summary = trainer.fit()
    assert summary["epochs_trained"] <= 10
    assert "early_stopped" in summary
    assert summary["best_epoch"] >= 1
