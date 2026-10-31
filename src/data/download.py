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
