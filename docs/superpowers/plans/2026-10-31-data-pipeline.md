# UIT-VSFC Data Acquisition and Preprocessing Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a robust, reproducible data acquisition, preprocessing, vocabulary indexing, and PyTorch DataLoader pipeline for the Vietnamese Students' Feedback Corpus (UIT-VSFC) to feed subsequent baseline and Hirota bilinear neural network models.

**Architecture:** A modular Python pipeline that pulls raw train/dev/test splits from verified raw GitHub mirrors, normalizes and tokenizes Vietnamese sentences, constructs a frequency-thresholded vocabulary from training data only, and exposes PyTorch `Dataset` and `collate_fn` implementations with dynamic padding.

**Tech Stack:** Python 3.12, PyTorch 2.5, pytest, urllib, json, re.

**Spec:** [docs/superpowers/specs/2026-10-31-data-pipeline-design.md](file:///e:/2027/NCKH/Bi-Linear%20Paper/docs/superpowers/specs/2026-10-31-data-pipeline-design.md)

## Global Constraints

- Python 3.12+ compatibility with standard libraries and PyTorch.
- Vocabulary must be constructed strictly from `train` split data to prevent evaluation data leakage.
- Padding token index `<pad>` must be fixed to `0`; Unknown token `<unk>` must be fixed to `1`.
- Raw data files and heavy runtime caches must be ignored by Git via `.gitignore`.
- Every task must include standalone unit tests executed with `pytest`.

## Review Focus

1. Empty or whitespace-only sentences in raw text files: return fallback token `['<unk>']` rather than empty tensor.
2. Label indices outside `{0, 1, 2}`: raise `ValueError` during data ingestion.
3. Out-of-vocabulary (OOV) tokens during validation/test tokenization: map reliably to index `1` (`<unk>`).
4. Sequences exceeding `max_len`: truncate cleanly to `max_len` without index out-of-bounds.
5. Unequal lengths in a batch: `collate_fn` pads shorter sequences with `0` (`<pad>`) and returns matching sequence lengths.

---

### Task 1: Environment Scaffolding and Git Configuration

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`
- Create: `src/__init__.py`
- Create: `src/data/__init__.py`
- Create: `tests/__init__.py`
- Test: `tests/test_scaffolding.py`

**Interfaces:**
- Consumes: None (Root setup)
- Produces: Base project structure and test runner configuration

- [ ] **Step 1: Write the failing test**

```python
# tests/test_scaffolding.py
from pathlib import Path

def test_project_structure_exists():
    root = Path(__file__).resolve().parent.parent
    assert (root / "src").is_dir(), "src directory missing"
    assert (root / "src" / "data").is_dir(), "src/data directory missing"
    assert (root / "requirements.txt").is_file(), "requirements.txt missing"
    assert (root / ".gitignore").is_file(), ".gitignore missing"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_scaffolding.py`  
Expected: FAIL with missing directories or files.

- [ ] **Step 3: Write minimal implementation**

Create `.gitignore`:
```gitignore
# Python artifacts
__pycache__/
*.py[cod]
*$py.class
*.so
.pytest_cache/
.coverage
htmlcov/

# Virtual environments
.venv/
venv/
ENV/

# Project Data & Checkpoints
data/raw/
results/checkpoints/
*.pt

# LaTeX Build Clutter
paper/*.aux
paper/*.log
paper/*.out
paper/*.bbl
paper/*.blg
paper/*.toc
paper/*.synctex.gz
```

Create `requirements.txt`:
```txt
torch>=2.2.0
scikit-learn>=1.4.0
pandas>=2.2.0
matplotlib>=3.8.0
seaborn>=0.13.0
tqdm>=4.66.0
pytest>=8.0.0
```

Create package marker files:
- `src/__init__.py`
- `src/data/__init__.py`
- `tests/__init__.py`

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_scaffolding.py`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add .gitignore requirements.txt src/ tests/
git commit -m "chore: setup project scaffolding and gitignore"
```

---

### Task 2: Vietnamese Text Normalizer and Tokenizer

**Files:**
- Create: `src/data/preprocessor.py`
- Test: `tests/test_preprocessor.py`

**Interfaces:**
- Consumes: Raw text strings (`str`)
- Produces: `clean_text(text: str) -> str`, `tokenize(text: str) -> list[str]`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_preprocessor.py
from src.data.preprocessor import clean_text, tokenize

def test_clean_text_removes_excessive_whitespace():
    raw = "  Slide  bài giảng   rất   tốt! \n\t "
    cleaned = clean_text(raw)
    assert cleaned == "slide bài giảng rất tốt !"

def test_tokenize_returns_token_list():
    cleaned = "slide bài giảng rất tốt !"
    tokens = tokenize(cleaned)
    assert tokens == ["slide", "bài", "giảng", "rất", "tốt", "!"]

def test_tokenize_empty_string_returns_fallback():
    tokens = tokenize("   ")
    assert tokens == ["<unk>"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_preprocessor.py`  
Expected: FAIL with `ModuleNotFoundError: No module named 'src.data.preprocessor'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/data/preprocessor.py
import re
from typing import List

_PUNCT_REGEX = re.compile(r"([.,!?\"':;()\[\]{}])")
_WHITESPACE_REGEX = re.compile(r"\s+")

def clean_text(text: str) -> str:
    """Normalize whitespace and separate punctuation marks."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Pad punctuation with spaces
    text = _PUNCT_REGEX.sub(r" \1 ", text)
    # Collapse multiple whitespaces
    text = _WHITESPACE_REGEX.sub(" ", text).strip()
    return text

def tokenize(text: str) -> List[str]:
    """Tokenize preprocessed Vietnamese text into a list of words/tokens."""
    cleaned = clean_text(text)
    if not cleaned:
        return ["<unk>"]
    tokens = cleaned.split(" ")
    return [t for t in tokens if t]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_preprocessor.py`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/data/preprocessor.py tests/test_preprocessor.py
git commit -m "feat(data): implement text normalization and tokenizer"
```

---

### Task 3: Vocabulary Builder and Numericalizer

**Files:**
- Create: `src/data/vocab.py`
- Test: `tests/test_vocab.py`

**Interfaces:**
- Consumes: Token lists from preprocessor (`List[List[str]]`)
- Produces: `Vocabulary` class with `build_from_tokens()`, `encode()`, `decode()`, `save()`, `load()`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_vocab.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_vocab.py`  
Expected: FAIL with `ModuleNotFoundError: No module named 'src.data.vocab'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/data/vocab.py
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Union

class Vocabulary:
    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"

    def __init__(self, token2idx: Dict[str, int]):
        self.token2idx = dict(token2idx)
        self.idx2token = {idx: token for token, idx in self.token2idx.items()}
        self.pad_idx = self.token2idx[self.PAD_TOKEN]
        self.unk_idx = self.token2idx[self.UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.token2idx)

    def __contains__(self, token: str) -> bool:
        return token in self.token2idx

    def __getitem__(self, token: str) -> int:
        return self.token2idx.get(token, self.unk_idx)

    @classmethod
    def build(cls, tokenized_texts: Iterable[List[str]], min_freq: int = 1) -> "Vocabulary":
        counter = Counter()
        for tokens in tokenized_texts:
            counter.update(tokens)

        token2idx = {cls.PAD_TOKEN: 0, cls.UNK_TOKEN: 1}
        idx = 2
        for token, count in counter.most_common():
            if count >= min_freq and token not in token2idx:
                token2idx[token] = idx
                idx += 1

        return cls(token2idx)

    def encode(self, tokens: List[str]) -> List[int]:
        return [self[token] for token in tokens]

    def decode(self, indices: List[int]) -> List[str]:
        return [self.idx2token.get(idx, self.UNK_TOKEN) for idx in indices]

    def save(self, filepath: Union[str, Path]) -> None:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.token2idx, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "Vocabulary":
        with open(filepath, "r", encoding="utf-8") as f:
            token2idx = json.load(f)
        return cls(token2idx)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_vocab.py`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/data/vocab.py tests/test_vocab.py
git commit -m "feat(data): implement vocabulary building and serialization"
```

---

### Task 4: UIT-VSFC Dataset Downloader and Split Loader

**Files:**
- Create: `src/data/download.py`
- Test: `tests/test_download.py`

**Interfaces:**
- Consumes: GitHub raw URLs for `train`, `dev`, `test` splits of UIT-VSFC
- Produces: `download_uit_vsfc(target_dir: Path) -> dict[str, list[dict]]`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_download.py
from pathlib import Path
from unittest.mock import patch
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_download.py`  
Expected: FAIL with `ModuleNotFoundError: No module named 'src.data.download'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/data/download.py
import urllib.request
from pathlib import Path
from typing import Dict, List

BASE_URL = "https://raw.githubusercontent.com/truongnh112/UIT-VSFC-repo/master/UIT-VSFC"
SPLITS = {
    "train": f"{BASE_URL}/train",
    "val": f"{BASE_URL}/dev",
    "test": f"{BASE_URL}/test"
}
FILES = ["sents.txt", "sentiments.txt", "topics.txt"]

def parse_split_files(sents_path: Path, sentiments_path: Path, topics_path: Path) -> List[Dict]:
    sents = sents_path.read_text(encoding="utf-8").splitlines()
    sentiments = sentiments_path.read_text(encoding="utf-8").splitlines()
    topics = topics_path.read_text(encoding="utf-8").splitlines()

    records = []
    for text, sent, top in zip(sents, sentiments, topics):
        text = text.strip()
        if not text:
            continue
        sent_val = int(sent.strip())
        top_val = int(top.strip())
        if sent_val not in (0, 1, 2):
            raise ValueError(f"Invalid sentiment label: {sent_val}")
        records.append({"text": text, "sentiment": sent_val, "topic": top_val})
    return records

def download_split(split_name: str, split_url: str, dest_dir: Path) -> Path:
    split_dir = dest_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        target_path = split_dir / filename
        if not target_path.exists():
            file_url = f"{split_url}/{filename}"
            urllib.request.urlretrieve(file_url, target_path)
    return split_dir

def load_or_download_uit_vsfc(data_dir: Path) -> Dict[str, List[Dict]]:
    raw_dir = Path(data_dir) / "raw"
    data = {}
    for split_key, url in SPLITS.items():
        split_dir = download_split(split_key, url, raw_dir)
        records = parse_split_files(
            split_dir / "sents.txt",
            split_dir / "sentiments.txt",
            split_dir / "topics.txt"
        )
        data[split_key] = records
    return data
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_download.py`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/data/download.py tests/test_download.py
git commit -m "feat(data): implement UIT-VSFC download and parser"
```

---

### Task 5: PyTorch Dataset, Collate Function, and DataLoader

**Files:**
- Create: `src/data/dataset.py`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: Processed records (`List[Dict]`), `Vocabulary`, batch size
- Produces: `UITVSFCDataset`, `collate_batch()`, `create_dataloader()`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_dataset.py
import torch
from src.data.dataset import UITVSFCDataset, collate_batch, create_dataloader
from src.data.vocab import Vocabulary

def test_dataset_item_format():
    records = [{"text": "thầy giảng tốt", "sentiment": 2}]
    vocab = Vocabulary.build([["thầy", "giảng", "tốt"]])
    ds = UITVSFCDataset(records, vocab, max_len=10)
    assert len(ds) == 1
    item = ds[0]
    assert "input_ids" in item
    assert "label" in item
    assert item["label"] == 2
    assert len(item["input_ids"]) == 3

def test_collate_batch_padding():
    batch = [
        {"input_ids": [2, 3, 4], "label": 2},
        {"input_ids": [5], "label": 0}
    ]
    collated = collate_batch(batch, pad_idx=0)
    assert collated["input_ids"].shape == (2, 3)
    assert collated["lengths"].tolist() == [3, 1]
    assert collated["labels"].tolist() == [2, 0]
    # Check that shorter sequence was padded with 0
    assert collated["input_ids"][1, 1].item() == 0
    assert collated["input_ids"][1, 2].item() == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dataset.py`  
Expected: FAIL with `ModuleNotFoundError: No module named 'src.data.dataset'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/data/dataset.py
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List
from src.data.preprocessor import tokenize
from src.data.vocab import Vocabulary

class UITVSFCDataset(Dataset):
    def __init__(self, records: List[Dict], vocab: Vocabulary, max_len: int = 128):
        self.records = records
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, any]:
        item = self.records[idx]
        tokens = tokenize(item["text"])
        indices = self.vocab.encode(tokens)[: self.max_len]
        return {
            "input_ids": indices,
            "label": item["sentiment"]
        }

def collate_batch(batch: List[Dict], pad_idx: int = 0) -> Dict[str, torch.Tensor]:
    lengths = [len(item["input_ids"]) for item in batch]
    max_len = max(lengths) if lengths else 0

    padded_ids = []
    labels = []
    for item in batch:
        ids = item["input_ids"]
        padding = [pad_idx] * (max_len - len(ids))
        padded_ids.append(ids + padding)
        labels.append(item["label"])

    return {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long),
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long)
    }

def create_dataloader(
    records: List[Dict],
    vocab: Vocabulary,
    batch_size: int = 64,
    shuffle: bool = True,
    max_len: int = 128
) -> DataLoader:
    dataset = UITVSFCDataset(records, vocab, max_len=max_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: collate_batch(b, pad_idx=vocab.pad_idx)
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_dataset.py`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/data/dataset.py tests/test_dataset.py
git commit -m "feat(data): implement PyTorch Dataset and dynamic collator"
```

---

### Task 6: End-to-End Pipeline CLI Script

**Files:**
- Create: `src/data/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: CLI invocation `python -m src.data.pipeline --data-dir data`
- Produces: Saved vocabulary at `data/processed/vocab.json`, summary stats printed, verify DataLoader execution

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pipeline.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pipeline.py`  
Expected: FAIL with `ModuleNotFoundError: No module named 'src.data.pipeline'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/data/pipeline.py
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from src.data.download import load_or_download_uit_vsfc
from src.data.preprocessor import tokenize
from src.data.vocab import Vocabulary
from src.data.dataset import create_dataloader

def run_pipeline(data_dir: Path, min_freq: int = 2, records_override: Optional[Dict[str, List[Dict]]] = None) -> Vocabulary:
    data_dir = Path(data_dir)
    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    if records_override is not None:
        data = records_override
    else:
        print(f"Downloading/loading UIT-VSFC into {data_dir}...")
        data = load_or_download_uit_vsfc(data_dir)

    print(f"Splits loaded: train={len(data['train'])}, val={len(data['val'])}, test={len(data['test'])}")

    # Build vocab strictly from train
    train_tokens = [tokenize(item["text"]) for item in data["train"]]
    vocab = Vocabulary.build(train_tokens, min_freq=min_freq)
    vocab_path = processed_dir / "vocab.json"
    vocab.save(vocab_path)
    print(f"Vocabulary built with {len(vocab)} tokens and saved to {vocab_path}")

    # Verify dataloader instantiation
    train_loader = create_dataloader(data["train"], vocab, batch_size=32)
    sample_batch = next(iter(train_loader))
    print(f"Sample batch verified: input_ids shape = {sample_batch['input_ids'].shape}, labels shape = {sample_batch['labels'].shape}")

    return vocab

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UIT-VSFC Data Pipeline")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data folder")
    parser.add_argument("--min-freq", type=int, default=2, help="Minimum token frequency for vocab")
    args = parser.parse_args()
    run_pipeline(Path(args.data_dir), min_freq=args.min_freq)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_pipeline.py`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/data/pipeline.py tests/test_pipeline.py
git commit -m "feat(data): implement end-to-end data pipeline script"
```
