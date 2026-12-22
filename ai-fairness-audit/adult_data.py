"""Load the official UCI Adult train and test files from a verified archive."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
SHA256 = "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb"
COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income",
]


def archive_path() -> Path:
    """Download once and verify the archive on every use."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "adult.zip"
    if not path.exists():
        with urlopen(URL, timeout=60) as response:
            content = response.read()
        if sha256(content).hexdigest() != SHA256:
            raise ValueError("Downloaded Adult archive has an unexpected checksum.")
        path.write_bytes(content)
    if sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Checksum mismatch for {path}; remove it and download again.")
    return path


def load_adult() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the official training and test records with binary income labels."""
    with ZipFile(archive_path()) as archive:
        frames = []
        for name in ("adult.data", "adult.test"):
            with archive.open(name) as file:
                frame = pd.read_csv(
                    file, names=COLUMNS, skipinitialspace=True, na_values="?", comment="|"
                )
            labels = frame["income"].str.strip().str.rstrip(".")
            if not labels.isin(["<=50K", ">50K"]).all():
                raise ValueError(f"Unexpected income label in {name}.")
            frame["income"] = (labels == ">50K").astype(int)
            frames.append(frame)
    return frames[0], frames[1]


if __name__ == "__main__":
    train, test = load_adult()
    print(f"Official training rows: {len(train):,}; test rows: {len(test):,}")
