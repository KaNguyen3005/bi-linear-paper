# tests/test_paper_figures.py
from pathlib import Path
import xml.etree.ElementTree as ET

def test_drawio_diagram_source():
    repo_root = Path(__file__).resolve().parent.parent
    drawio_file = repo_root / "paper" / "figures" / "src" / "data_pipeline.drawio"

    assert drawio_file.exists(), f"Draw.io diagram {drawio_file} does not exist"
    assert drawio_file.stat().st_size > 1000, "Draw.io file is suspiciously small or empty"

    # Validate well-formed XML
    tree = ET.parse(drawio_file)
    root = tree.getroot()
    assert root.tag in ["mxGraphModel", "mxfile"], f"Expected root <mxGraphModel> or <mxfile>, got <{root.tag}>"

    # Verify key pipeline stages are represented
    xml_content = drawio_file.read_text(encoding="utf-8")
    assert "Stage 1: Raw Data Ingestion" in xml_content
    assert "Stage 2: Text Preprocessing" in xml_content
    assert "Stage 3: Vocabulary Mapping" in xml_content
    assert "Stage 4: PyTorch Batching" in xml_content
