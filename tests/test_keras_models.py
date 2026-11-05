import os
import pytest
import numpy as np

# Ensure PyTorch backend for Keras 3
os.environ["KERAS_BACKEND"] = "torch"
import keras

from src.models.keras_models import (
    build_hirota_binn,
    build_lstm_classifier,
    build_simplernn_classifier,
    build_transformer_classifier,
)
from src.models.plot_keras_models import plot_model_diagram


@pytest.fixture
def dummy_batch():
    batch_size = 4
    seq_len = 16
    x = np.random.randint(1, 1000, size=(batch_size, seq_len)).astype("int32")
    y = np.random.randint(0, 3, size=(batch_size,)).astype("int32")
    return x, y


def test_hirota_binn_keras_forward_and_training(dummy_batch):
    x, y = dummy_batch
    model = build_hirota_binn(vocab_size=1000, embed_dim=64, hidden_dim=64, num_classes=3, seq_len=16)

    # Forward pass output shape
    out = model(x)
    assert out.shape == (4, 3)

    # Compile and train 1 step
    model.compile(
        optimizer="adam",
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    history = model.fit(x, y, epochs=1, batch_size=4, verbose=0)
    assert "loss" in history.history


def test_lstm_classifier_keras_forward_and_training(dummy_batch):
    x, y = dummy_batch
    model = build_lstm_classifier(vocab_size=1000, embed_dim=64, hidden_dim=64, num_classes=3, seq_len=16)

    out = model(x)
    assert out.shape == (4, 3)

    model.compile(optimizer="adam", loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    history = model.fit(x, y, epochs=1, batch_size=4, verbose=0)
    assert "loss" in history.history


def test_simplernn_classifier_keras_forward_and_training(dummy_batch):
    x, y = dummy_batch
    model = build_simplernn_classifier(vocab_size=1000, embed_dim=64, hidden_dim=64, num_classes=3, seq_len=16)

    out = model(x)
    assert out.shape == (4, 3)

    model.compile(optimizer="adam", loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    history = model.fit(x, y, epochs=1, batch_size=4, verbose=0)
    assert "loss" in history.history


def test_transformer_classifier_keras_forward_and_training(dummy_batch):
    x, y = dummy_batch
    model = build_transformer_classifier(
        vocab_size=1000, embed_dim=64, num_heads=4, dim_feedforward=128, num_layers=2, num_classes=3, seq_len=16
    )

    out = model(x)
    assert out.shape == (4, 3)

    model.compile(optimizer="adam", loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    history = model.fit(x, y, epochs=1, batch_size=4, verbose=0)
    assert "loss" in history.history


def test_plot_keras_models_generates_file(tmp_path):
    out_file = plot_model_diagram(
        model_name="hirota_binn",
        output_dir=str(tmp_path),
        file_format="png",
        dpi=150,
    )
    assert out_file.exists()
    assert out_file.stat().st_size > 0
