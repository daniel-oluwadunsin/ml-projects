"""Download and read the official MasakhaPOS word and tag splits."""

from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
from urllib.request import urlopen
import unicodedata

REVISION = "376f4161f0425584d4bd7664122b56fa026926d3"
BASE_URL = f"https://raw.githubusercontent.com/masakhane-io/masakhane-pos/{REVISION}/data"
CACHE = Path(__file__).resolve().parent / "data" / "cache"
HASHES = {
    "yor/train": "767f14818248a02338371fcf2a14caa9fe31cf470f87a955adc543d5eaa00322",
    "yor/dev": "b3100ed320c69c1d6798b6d0fb2edaa54d07bc3d85d056298b5b8c64801500b4",
    "yor/test": "6aa93429da3f3895d1873a9bf1784cc468bd3b19f7e6c1f8a79a1525b2a7510d",
    "hau/train": "042d6e5bc424028940527627616d2721f99100e01049a3026525394900d13373",
    "hau/dev": "e226cdca33ec125f70f8d0e0c2e6c69de91d547cbda2d00bceb409c819824abe",
    "hau/test": "7240ca5d6310ceaf2c5db27e2052667d7e0def66361ec7e81e2c830d4cead807",
}


def load_split(language: str, split: str) -> list[list[tuple[str, str]]]:
    key = f"{language}/{split}"
    expected = HASHES[key]
    path = CACHE / f"{key}.txt"
    if not path.exists():
        url = f"{BASE_URL}/{key}.txt"
        if shutil.which("curl"):
            content = subprocess.run(
                ["curl", "--fail", "--location", "--silent", "--show-error", "--max-time", "90", url],
                check=True, capture_output=True,
            ).stdout
        else:
            with urlopen(url, timeout=60) as response:
                content = response.read()
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Unexpected checksum for {key}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    sentences, sentence = [], []
    for line in content.decode("utf-8").splitlines() + [""]:
        if line.strip():
            word, tag = line.rsplit(maxsplit=1)
            sentence.append((word, tag))
        elif sentence:
            sentences.append(sentence)
            sentence = []
    return sentences


def remove_marks(word: str) -> str:
    """Remove combining marks, including Yoruba underdots and tone marks."""
    decomposed = unicodedata.normalize("NFD", word)
    return unicodedata.normalize(
        "NFC", "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    )


if __name__ == "__main__":
    for key in HASHES:
        language, split = key.split("/")
        sentences = load_split(language, split)
        print(f"{key}: {len(sentences)} sentences, {sum(map(len, sentences))} tokens")
