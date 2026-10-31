from pathlib import Path
from src.data.pipeline import run_pipeline

def test_run_pipeline_creates_vocab(tmp_path):
    mock_records = {
        "train": [{"text": "môn học hay", "sentiment": 2, "topic": 0}],
        "val": [{"text": "tài liệu tốt", "sentiment": 2, "topic": 0}],
        "test": [{"text": "bình thường", "sentiment": 1, "topic": 0}]
    }
    vocab = run_pipeline(data_dir=tmp_path, records_override=mock_records)
    assert (tmp_path / "processed" / "vocab.json").exists()
    assert len(vocab) >= 2
