import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Union

class Vocabulary:
    PAD_TOKEN = "<pad>" #Id: 0
    UNK_TOKEN = "<unk>" #Id: 1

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
