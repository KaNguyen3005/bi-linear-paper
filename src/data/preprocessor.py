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
