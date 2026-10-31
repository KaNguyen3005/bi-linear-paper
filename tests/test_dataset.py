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
