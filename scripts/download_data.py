"""Download the public ADE Corpus V2 (sentence classification) into data/raw/.

Source: Gurulingappa et al. (2012), "Development of a benchmark corpus to support the automatic extraction of
drug-related adverse effects from medical case reports", J. Biomed. Inform. 45(5). Mirror on the Hugging Face Hub.
The data is not redistributed in this repo; run this script once.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

URL = ("https://huggingface.co/datasets/ade-benchmark-corpus/ade_corpus_v2/resolve/main/"
       "Ade_corpus_v2_classification/train-00000-of-00001.parquet")
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "ade_corpus_v2_classification.parquet"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if not OUT.exists():
        urllib.request.urlretrieve(URL, OUT)
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"{OUT.relative_to(OUT.parents[2])}  {OUT.stat().st_size / 1e6:.1f} MB  sha256 {digest[:16]}")


if __name__ == "__main__":
    main()
