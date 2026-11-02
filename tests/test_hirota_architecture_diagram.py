# tests/test_hirota_architecture_diagram.py
from pathlib import Path
import xml.etree.ElementTree as ET
from src.models.inspect_model import inspect_hirota_architecture

def test_drawio_architecture_diagram():
    repo_root = Path(__file__).resolve().parent.parent
    diagram_path = repo_root / "paper" / "figures" / "src" / "hirota_binn_architecture.drawio"

    assert diagram_path.exists(), f"Diagram {diagram_path} does not exist"
    assert diagram_path.stat().st_size > 1500, "Diagram file is suspiciously small"

    tree = ET.parse(diagram_path)
    root = tree.getroot()
    assert root.tag in ["mxGraphModel", "mxfile"], f"Expected root <mxGraphModel> or <mxfile>, got <{root.tag}>"

    content = diagram_path.read_text(encoding="utf-8")
    assert "Hirota" in content
    assert "BiLSTM" in content or "LSTM" in content
    assert "Embedding" in content

def test_pytorch_architecture_inspector(tmp_path):
    report_file = tmp_path / "test_arch.md"
    summary_text = inspect_hirota_architecture(
        vocab_size=100,
        embed_dim=32,
        hidden_dim=32,
        num_classes=3,
        batch_size=2,
        seq_len=10,
        output_path=report_file
    )
    assert "HirotaBiNN" in summary_text
    assert "HirotaBilinearFusion" in summary_text
    assert report_file.exists()
    assert report_file.read_text(encoding="utf-8").startswith("# Hirota-BiNN Architecture Summary")
