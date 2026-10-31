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
