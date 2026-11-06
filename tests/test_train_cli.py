# tests/test_train_cli.py
import pytest
from pathlib import Path
from src.train import build_model, get_device, run_training
from src.data.dataset import create_dataloader
from src.data.vocab import Vocabulary

def test_build_model_registry():
    vocab_size = 100
    for name in ["hirota", "hirota_v2", "rnn", "lstm", "transformer"]:
        model = build_model(name, vocab_size=vocab_size, embed_dim=32, hidden_dim=32)
        assert model is not None

def test_dry_run_execution(tmp_path: Path):
    output_dir = tmp_path / "results"
    checkpoint_dir = tmp_path / "checkpoints"
    results = run_training(
        model_name="hirota_v2",
        data_dir=Path("data"),
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        epochs=1,
        batch_size=8,
        lr=1e-3,
        weight_decay=1e-4,
        label_smoothing=0.1,
        patience=3,
        early_stopping_metric="val_loss",
        scheduler_type="cosine",
        device="cpu",
        dry_run=True,
        use_balanced_sampler=True
    )
    assert results is not None
    assert "test_metrics" in results
    assert "early_stopped" in results
    assert (output_dir / "hirota_v2_results.json").exists()

def test_balanced_dataloader_sampler():
    # Heavily imbalanced records: 90 of class 0, 5 of class 1, 5 of class 2
    records = [{"text": "tốt", "sentiment": 0}] * 90 + \
              [{"text": "bình thường", "sentiment": 1}] * 5 + \
              [{"text": "tệ", "sentiment": 2}] * 5
    vocab = Vocabulary.build([["tốt"], ["bình", "thường"], ["tệ"]])
    loader = create_dataloader(records, vocab, batch_size=30, use_balanced_sampler=True)
    batch = next(iter(loader))
    labels = batch["labels"].tolist()
    # In a balanced batch of 30, minority classes (1 and 2) must appear multiple times
    assert labels.count(1) > 0
    assert labels.count(2) > 0
