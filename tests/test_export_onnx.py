# tests/test_export_onnx.py
from pathlib import Path
import pytest
import onnx
from src.models.export_onnx import export_model_to_onnx


@pytest.mark.parametrize("model_name", ["hirota_binn", "lstm", "rnn", "transformer"])
def test_export_model_to_onnx(tmp_path, model_name):
    onnx_file = export_model_to_onnx(
        model_name=model_name,
        output_dir=str(tmp_path),
        vocab_size=100,
        embed_dim=16,
        hidden_dim=16,
        num_classes=3,
        seq_len=16,
    )
    assert onnx_file.exists()
    assert onnx_file.stat().st_size > 0

    # Validate ONNX schema and graph integrity
    model = onnx.load(str(onnx_file))
    onnx.checker.check_model(model)
