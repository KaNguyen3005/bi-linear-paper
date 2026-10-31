import tempfile
from pathlib import Path
from src.data.vocab import Vocabulary

def test_vocab_indexing_and_special_tokens():
    corpus = [
        ["thầy", "dạy", "rất", "nhiệt", "tình"],
        ["bài", "tập", "rất", "khó"],
        ["thầy", "nhiệt", "tình"]
    ]
    vocab = Vocabulary.build(corpus, min_freq=2)
    assert vocab.pad_idx == 0
    assert vocab.unk_idx == 1
    assert "<pad>" in vocab
    assert "<unk>" in vocab
    # "rất", "thầy", "nhiệt", "tình" occur >= 2 times
    assert "rất" in vocab
    assert "thầy" in vocab
    # "tập" occurs 1 time -> excluded when min_freq=2
    assert "tập" not in vocab

def test_vocab_encode_decode():
    corpus = [["giáo", "trình", "tốt"], ["giáo", "trình", "rõ", "ràng"]]
    vocab = Vocabulary.build(corpus, min_freq=1)
    encoded = vocab.encode(["giáo", "trình", "chưa_biết"])
    assert encoded[0] == vocab["giáo"]
    assert encoded[1] == vocab["trình"]
    assert encoded[2] == vocab.unk_idx

def test_vocab_save_and_load():
    corpus = [["học", "tập"]]
    vocab = Vocabulary.build(corpus, min_freq=1)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "vocab.json"
        vocab.save(path)
        loaded_vocab = Vocabulary.load(path)
        assert len(loaded_vocab) == len(vocab)
        assert loaded_vocab["học"] == vocab["học"]
