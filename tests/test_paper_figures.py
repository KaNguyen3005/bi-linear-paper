# tests/test_paper_figures.py
from pathlib import Path
import subprocess
import sys

def test_pipeline_diagram_generation():
    repo_root = Path(__file__).resolve().parent.parent
    src_script = repo_root / "paper" / "figures" / "src" / "generate_pipeline_diagram.py"
    export_dir = repo_root / "paper" / "figures" / "exports"
    pdf_path = export_dir / "data_pipeline.pdf"
    png_path = export_dir / "data_pipeline.png"

    assert src_script.exists(), f"Generator script {src_script} does not exist"

    # Execute generator script
    result = subprocess.run([sys.executable, str(src_script)], capture_output=True, text=True)
    assert result.returncode == 0, f"Generator failed with error: {result.stderr}"

    # Verify exported assets exist and are non-empty
    assert pdf_path.exists(), f"PDF output {pdf_path} was not created"
    assert pdf_path.stat().st_size > 5000, "PDF output is suspiciously small or empty"

    assert png_path.exists(), f"PNG output {png_path} was not created"
    assert png_path.stat().st_size > 5000, "PNG output is suspiciously small or empty"
