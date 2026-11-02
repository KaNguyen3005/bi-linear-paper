# tests/test_hirota_architecture_diagram.py
from pathlib import Path
import xml.etree.ElementTree as ET
import sys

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

def test_python_architecture_plotter(tmp_path):
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "paper" / "figures" / "src" / "plot_hirota_architecture.py"

    assert script_path.exists(), f"Plotter script {script_path} does not exist"

    # Import and run directly into tmp_path to prevent mutating tracked git repository files
    sys.path.insert(0, str(repo_root))
    from paper.figures.src.plot_hirota_architecture import plot_hirota_architecture

    plot_hirota_architecture(tmp_path)
    pdf_out = tmp_path / "hirota_binn_architecture.pdf"
    png_out = tmp_path / "hirota_binn_architecture.png"

    assert pdf_out.exists() and pdf_out.stat().st_size > 5000
    assert png_out.exists() and png_out.stat().st_size > 5000
