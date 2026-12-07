"""Three text representations from the thesis. Each builder is fitted on the training texts only.

- TF-IDF on word tokens.
- Mean of the pretrained word2vec vectors of the words in a text.
- TF-IDF-weighted mean of the word2vec vectors (the TF-IDF weights are fitted on the training texts).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
W2V_PATH = ROOT / "data" / "embeddings" / "word2vec-google-news-300.gz"

FeatureBuilder = Callable[[Sequence[str], Sequence[str]], tuple]


def load_word2vec(path: Path | str = W2V_PATH, limit: int | None = 500_000):
    """Google News word2vec. limit keeps the most frequent words only (500k words use about 0.6 GB of RAM)."""
    from gensim.models import KeyedVectors
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_word2vec.py")
    return KeyedVectors.load_word2vec_format(str(path), binary=True, limit=limit)


class WordVectors:
    """A small dict-backed copy of the vectors for one corpus, so the full model does not stay in memory."""

    def __init__(self, vectors: dict[str, np.ndarray], vector_size: int):
        self._v, self.vector_size = vectors, vector_size

    def __contains__(self, word: str) -> bool:
        return word in self._v

    def __getitem__(self, word: str) -> np.ndarray:
        return self._v[word]

    def __len__(self) -> int:
        return len(self._v)


def restrict_to_corpus(wv, texts: Sequence[str]) -> WordVectors:
    """Keep only the vectors of words that occur (lowercased) in `texts`."""
    words = {w.lower() for t in texts for w in str(t).split()}
    return WordVectors({w: np.asarray(wv[w], dtype=np.float32) for w in words if w in wv}, wv.vector_size)


def _tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(lowercase=True, token_pattern=r"\b\w+\b")


def tfidf_features(train_texts: Sequence[str], test_texts: Sequence[str]):
    vec = _tfidf()
    return vec.fit_transform(train_texts), vec.transform(test_texts)


def w2v_mean(texts: Sequence[str], wv) -> np.ndarray:
    """Average of the vectors of the in-vocabulary words; a zero vector if no word is known."""
    out = np.zeros((len(texts), wv.vector_size), dtype=np.float32)
    for i, text in enumerate(texts):
        vecs = [wv[w.lower()] for w in str(text).split() if w.lower() in wv]
        if vecs:
            out[i] = np.mean(vecs, axis=0)
    return out


def w2v_coverage(texts: Sequence[str], wv) -> float:
    """Share of word tokens that have a word2vec vector."""
    tokens = [w.lower() for t in texts for w in str(t).split()]
    return sum(w in wv for w in tokens) / max(len(tokens), 1)


def make_w2v_mean_features(wv) -> FeatureBuilder:
    def build(train_texts, test_texts):
        return w2v_mean(train_texts, wv), w2v_mean(test_texts, wv)
    return build


def _tfidf_weighted(X_tfidf: sparse.csr_matrix, emb: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Row i = sum_w tfidf[i, w] * vec[w] / sum_w tfidf[i, w], over words w that have a vector."""
    X = X_tfidf.multiply(known[None, :]).tocsr()
    weight = np.asarray(X.sum(axis=1)).ravel()
    out = np.asarray(X @ emb, dtype=np.float32)
    nonzero = weight > 0
    out[nonzero] /= weight[nonzero, None]
    return out


def make_w2v_tfidf_features(wv) -> FeatureBuilder:
    def build(train_texts, test_texts):
        vec = _tfidf()
        X_train = vec.fit_transform(train_texts)
        X_test = vec.transform(test_texts)
        vocab = vec.get_feature_names_out()
        known = np.array([w in wv for w in vocab], dtype=np.float32)
        emb = np.zeros((len(vocab), wv.vector_size), dtype=np.float32)
        for j, w in enumerate(vocab):
            if known[j]:
                emb[j] = wv[w]
        return _tfidf_weighted(X_train, emb, known), _tfidf_weighted(X_test, emb, known)
    return build
