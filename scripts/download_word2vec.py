"""Download the pretrained Google News word2vec vectors (300 dimensions) into data/embeddings/.

This is the same model as gensim's "word2vec-google-news-300", fetched as a file so it can be loaded with a
vocabulary limit (the full model needs about 3.6 GB of RAM). The download is about 1.7 GB.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

URL = ("https://github.com/RaRe-Technologies/gensim-data/releases/download/"
       "word2vec-google-news-300/word2vec-google-news-300.gz")
OUT = Path(__file__).resolve().parents[1] / "data" / "embeddings" / "word2vec-google-news-300.gz"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        print("already there:", OUT)
        return
    tmp = OUT.with_suffix(".part")
    urllib.request.urlretrieve(URL, tmp)
    tmp.rename(OUT)
    print(f"wrote {OUT}  {OUT.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
