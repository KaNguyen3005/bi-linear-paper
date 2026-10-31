# Project Architecture & Data Pipeline Spec: UIT-VSFC Dataset Preparation

**Topic:** Hirota Bilinear Neural Network Architecture for Deep Learning-Based Sentiment Analysis of Vietnamese Student Feedback  
**Date:** 2026-10-31  
**Status:** Approved  

---

## 1. Project Context & Top-Level Repository Structure

The project adopts **Approach 1 (Modular Pipeline & Decoupled Runner)** to ensure reproducible benchmarking of bilinear architectures against standard baselines (SimpleRNN, LSTM, Transformer) under a tight timeline.

```
Bi-Linear Paper/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                 # Downloaded raw UIT-VSFC splits (Git-ignored)
│   └── processed/           # Processed JSONL/CSV splits and vocab.json
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── download.py      # Automated UIT-VSFC downloader
│   │   ├── preprocessor.py  # Vietnamese text normalizer & tokenizer
│   │   ├── vocab.py         # Vocabulary builder & numericalizer
│   │   └── dataset.py       # PyTorch Dataset and DataLoader collator
│   ├── models/              # (Subsequent milestone: baselines & Hirota-BiNN)
│   └── utils/               # (Subsequent milestone: seed, logging, plotting)
├── experiments/             # (Subsequent milestone: train, evaluate, export)
├── results/                 # (Subsequent milestone: metrics & checkpoints)
├── paper/                   # (Subsequent milestone: LaTeX manuscript)
└── tests/                   # Pytest test suite
    ├── test_preprocessor.py
    ├── test_vocab.py
    └── test_dataset.py
```

---

## 2. Data Pipeline Design: Scope & Requirements

### 2.1 Target Dataset: UIT-VSFC
* **Full Name:** Vietnamese Students' Feedback Corpus (UIT-VSFC).
* **Source:** Hugging Face `uitnlp/vietnamese_students_feedback` (or official GitHub raw release).
* **Format:**
  * Sentence / Text: Student feedback comment.
  * Sentiment Label: 3 classes (`0: Negative`, `1: Neutral`, `2: Positive`).
  * Topic Label (optional auxiliary): 4 classes (`0: Lecturer`, `1: Curriculum`, `2: Facility`, `3: Others`). For our primary paper thesis, sentiment classification is the main target.
* **Standard Splits:** Train (~11,426 samples), Validation (~1,583 samples), Test (~3,166 samples).

### 2.2 Text Preprocessing & Normalization
* **Lowercase & Whitespace normalization:** Remove redundant whitespaces, strip leading/trailing spaces.
* **Vietnamese Diacritics & Teencode Normalization:** Standardize common abbreviations and tone markings.
* **Tokenization:** Segment words using whitespace or Vietnamese word segmentation (`underthesea.word_tokenize` / regex tokenizer).
* **Special Tokens:**
  * `<pad>`: Index 0 (Padding token)
  * `<unk>`: Index 1 (Unknown word token)

### 2.3 Vocabulary & Encoding
* Vocabulary built strictly from the `train` split (to prevent data leakage into validation/test).
* Frequency threshold `min_freq=2` to filter singleton noise and bound vocabulary size.
* Export vocabulary to `data/processed/vocab.json` for deterministic inference and reproducibility.

### 2.4 PyTorch Dataset & Batch Collation
* `UITVSFCDataset`: Implements standard `torch.utils.data.Dataset` interface returning `input_ids` and `label`.
* `collate_fn`: Dynamically pads variable-length text sequences in a batch up to the batch maximum sequence length (or a fixed `max_len=128`), producing:
  * `input_ids`: Tensor of shape `[batch_size, seq_len]` (dtype `torch.long`).
  * `lengths`: Tensor of sequence lengths `[batch_size]` for packed sequences or RNN masking.
  * `labels`: Tensor of shape `[batch_size]` (dtype `torch.long`).

### 2.5 Deliverables
1. `data/raw/` containing verified raw splits.
2. `data/processed/` containing `train.jsonl`, `val.jsonl`, `test.jsonl`, and `vocab.json`.
3. Tested `src/data/` module providing `get_dataloaders(batch_size=64)` ready for model consumption.
