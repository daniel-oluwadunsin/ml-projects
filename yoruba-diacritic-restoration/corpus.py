"""Load the pinned Yoruba portion of MasakhaPOS for restoration."""

from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
from urllib.request import urlopen
import unicodedata

REVISION = "376f4161f0425584d4bd7664122b56fa026926d3"
BASE_URL = f"https://raw.githubusercontent.com/masakhane-io/masakhane-pos/{REVISION}/data/yor"
CACHE = Path(__file__).resolve().parent / "data" / "cache"
HASHES = {
    "train": "767f14818248a02338371fcf2a14caa9fe31cf470f87a955adc543d5eaa00322",
    "dev": "b3100ed320c69c1d6798b6d0fb2edaa54d07bc3d85d056298b5b8c64801500b4",
    "test": "6aa93429da3f3895d1873a9bf1784cc468bd3b19f7e6c1f8a79a1525b2a7510d",
}


def remove_marks(text: str) -> str:
    """Remove combining marks, including Yoruba tone marks and underdots."""
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize(
        "NFC", "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    )


def load_split(split: str) -> list[list[str]]:
    expected = HASHES[split]
    path = CACHE / f"{split}.txt"
    if not path.exists():
        url = f"{BASE_URL}/{split}.txt"
        if shutil.which("curl"):
            content = subprocess.run(
                ["curl", "--fail", "--location", "--silent", "--show-error", "--max-time", "90", url],
                check=True, capture_output=True,
            ).stdout
        else:
            with urlopen(url, timeout=60) as response:
                content = response.read()
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Unexpected checksum for {split}")
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    sentences, words = [], []
    for line in content.decode("utf-8").splitlines() + [""]:
        if line.strip():
            word, _ = line.rsplit(maxsplit=1)
            words.append(unicodedata.normalize("NFC", word))
        elif words:
            sentences.append(words)
            words = []
    return sentences


def load_splits():
    """Keep official order and remove repeated unmarked sentences across splits."""
    seen = set()
    splits, removed = {}, {}
    for split in ("train", "dev", "test"):
        kept, duplicates = [], 0
        for words in load_split(split):
            key = remove_marks(" ".join(words)).casefold()
            if key in seen:
                duplicates += 1
            else:
                kept.append(words)
                seen.add(key)
        splits[split], removed[split] = kept, duplicates
    return splits, removed
