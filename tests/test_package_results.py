# tests/test_package_results.py
import pytest
import json
from pathlib import Path
from package_results import generate_consolidated_summary, create_archive

def test_generate_consolidated_summary(tmp_path: Path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    dummy_result = {
        "model_name": "hirota",
        "total_train_time": 120.5,
        "test_metrics": {
            "accuracy": 0.885,
            "macro_precision": 0.871,
            "macro_recall": 0.865,
            "macro_f1": 0.868
        },
        "latency_ms": 1.25,
        "throughput": 800.0,
        "param_count": 250000
    }
    with open(results_dir / "hirota_results.json", "w") as f:
        json.dump(dummy_result, f)

    df, latex_str = generate_consolidated_summary(results_dir)
    assert len(df) == 1
    assert "tabular" in latex_str
    assert "Hirota-BiNN" in latex_str
    assert (results_dir / "summary.csv").exists()
    assert (results_dir / "table.tex").exists()

def test_create_archive(tmp_path: Path):
    bundle_path = tmp_path / "bundle.tar.gz"
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    (res_dir / "dummy.txt").write_text("hello")
    chk_dir = tmp_path / "checkpoints"
    chk_dir.mkdir()
    (chk_dir / "model.pt").write_text("weights")

    create_archive(bundle_path, [res_dir, chk_dir])
    assert bundle_path.exists()
    assert bundle_path.stat().st_size > 0
