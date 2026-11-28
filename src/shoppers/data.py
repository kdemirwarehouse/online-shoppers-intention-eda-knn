"""Data loading helpers for the UCI Online Shoppers Purchasing Intention dataset."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "data" / "raw" / "online_shoppers_intention.csv"
TARGET = "Revenue"


def download(dest: Path = DEFAULT_PATH, url: str = UCI_URL) -> Path:
    """Download the UCI zip and extract the CSV to ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=60) as resp:  # noqa: S310 - fixed https URL
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        dest.write_bytes(zf.read(name))
    return dest


def load(path: Path = DEFAULT_PATH, drop_duplicates: bool = True) -> pd.DataFrame:
    """Load the dataset, downloading it first if it is missing.

    The raw file has 125 exact duplicate rows; keeping them lets identical sessions
    land in both train and test folds, which inflates scores, so they are dropped.
    """
    path = Path(path)
    if not path.exists():
        download(path)
    df = pd.read_csv(path)
    df[TARGET] = df[TARGET].astype(int)
    df["Weekend"] = df["Weekend"].astype(int)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df
