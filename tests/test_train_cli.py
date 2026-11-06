# tests/test_train_cli.py
import pytest
from pathlib import Path
from src.train import build_model, get_device, run_training

def test_build_model_registry():
    vocab_size = 100
    for name in ["hirota", "rnn", "lstm", "transformer"]:
        model = build_model(name, vocab_size=vocab_size, embed_dim=32, hidden_dim=32)
        assert model is not None

def test_dry_run_execution(tmp_path: Path):
    output_dir = tmp_path / "results"
    checkpoint_dir = tmp_path / "checkpoints"
    results = run_training(
        model_name="hirota",
        data_dir=Path("data"),
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        epochs=1,
        batch_size=8,
        lr=1e-3,
        device="cpu",
        dry_run=True
    )
    assert results is not None
    assert "test_metrics" in results
    assert (output_dir / "hirota_results.json").exists()
