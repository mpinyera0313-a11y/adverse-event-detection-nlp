"""Load labelled text into one table: doc_id, group, text, label.

`group` is the unit that must never be split across train, validation and test. In the thesis it was the call
(an original transcript and its back-translated copy share a group). In the public stand-in every sentence is
its own group, after removing exact duplicates.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ADE_PATH = ROOT / "data" / "raw" / "ade_corpus_v2_classification.parquet"


def load_ade(path: Path | str = ADE_PATH) -> pd.DataFrame:
    """ADE Corpus V2 sentences, label 1 = the sentence describes an adverse drug event.

    About 11% of the sentences appear more than once with the same label. Duplicates are dropped so the same
    sentence can never sit in both the training and the test split.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    df = pd.read_parquet(path)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df = df.rename_axis("doc_id").reset_index()
    df["group"] = df["doc_id"]
    return df[["doc_id", "group", "text", "label"]]


def load_csv(path: Path | str, text_col: str, label_col: str, group_col: str | None = None) -> pd.DataFrame:
    """Any labelled CSV with one text per row. Pass group_col when several rows come from the same source
    (for example a document and its translation), so they stay in the same split."""
    raw = pd.read_csv(path)
    df = pd.DataFrame({
        "text": raw[text_col].astype(str),
        "label": raw[label_col].astype(int),
    })
    df["group"] = raw[group_col].values if group_col else range(len(df))
    df = df.rename_axis("doc_id").reset_index()
    return df[["doc_id", "group", "text", "label"]]
