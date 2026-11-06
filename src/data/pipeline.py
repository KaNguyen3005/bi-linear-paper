import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Any
import torch
from src.data.download import load_or_download_uit_vsfc
from src.data.preprocessor import tokenize
from src.data.vocab import Vocabulary
from src.data.dataset import create_dataloader

def compute_class_weights(records: List[Dict], num_classes: int = 3) -> Dict[str, Any]:
    """
    Computes balanced inverse-frequency class weights:
      w_c = N / (C * N_c)
    """
    counts = Counter(item["sentiment"] for item in records)
    total = len(records)
    weights = {}
    for c in range(num_classes):
        cnt = counts.get(c, 0)
        w = total / (num_classes * max(cnt, 1)) if total > 0 else 1.0
        weights[str(c)] = float(w)

    return {
        "counts": {str(c): counts.get(c, 0) for c in range(num_classes)},
        "total": total,
        "weights": weights
    }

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

    # Compute and save class distribution & balanced weights
    class_stats = compute_class_weights(data["train"], num_classes=3)
    weights_path = processed_dir / "class_weights.json"
    with open(weights_path, "w", encoding="utf-8") as f:
        json.dump(class_stats, f, indent=2)
    print(f"Class distribution & balanced weights computed and saved to {weights_path}:")
    for c, w in class_stats["weights"].items():
        cnt = class_stats["counts"][c]
        print(f"  Class {c}: count={cnt} ({cnt/class_stats['total']*100:.1f}%), balanced weight={w:.4f}")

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
