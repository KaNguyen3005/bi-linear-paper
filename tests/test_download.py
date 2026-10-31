from pathlib import Path
from src.data.download import parse_split_files, load_or_download_uit_vsfc

def test_parse_split_files(tmp_path):
    sents_file = tmp_path / "sents.txt"
    sentiments_file = tmp_path / "sentiments.txt"
    topics_file = tmp_path / "topics.txt"

    sents_file.write_text("thầy dạy hay .\nbài tập khó .\n", encoding="utf-8")
    sentiments_file.write_text("2\n0\n", encoding="utf-8")
    topics_file.write_text("0\n1\n", encoding="utf-8")

    records = parse_split_files(sents_file, sentiments_file, topics_file)
    assert len(records) == 2
    assert records[0] == {"text": "thầy dạy hay .", "sentiment": 2, "topic": 0}
    assert records[1] == {"text": "bài tập khó .", "sentiment": 0, "topic": 1}
