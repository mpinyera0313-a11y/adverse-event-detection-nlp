import numpy as np

from aedetect.features import make_w2v_tfidf_features, tfidf_features, w2v_mean


class TinyVectors:
    """Stand-in for gensim KeyedVectors with three known words."""
    vector_size = 2
    _v = {"rash": np.array([1.0, 0.0]), "fever": np.array([0.0, 1.0]), "drug": np.array([1.0, 1.0])}

    def __contains__(self, w):
        return w in self._v

    def __getitem__(self, w):
        return self._v[w]


def test_tfidf_vocabulary_comes_from_train_only():
    X_tr, X_te = tfidf_features(["rash fever"], ["unseen word"])
    assert X_tr.shape[1] == 2 and X_te.nnz == 0


def test_w2v_mean_skips_unknown_words_and_handles_empty():
    out = w2v_mean(["rash fever unknown", "nothing known"], TinyVectors())
    assert np.allclose(out[0], [0.5, 0.5]) and np.allclose(out[1], 0)


def test_tfidf_weighted_matches_loop_version():
    wv = TinyVectors()
    train = ["rash rash fever", "drug fever", "rash unknownword"]
    X_tr, _ = make_w2v_tfidf_features(wv)(train, train)
    X_tfidf, _ = tfidf_features(train, train)
    from sklearn.feature_extraction.text import TfidfVectorizer
    vocab = TfidfVectorizer(token_pattern=r"\b\w+\b").fit(train).get_feature_names_out()
    for i in range(len(train)):
        row = X_tfidf[i].toarray().ravel()
        num = sum(row[j] * wv[w] for j, w in enumerate(vocab) if w in wv and row[j] > 0)
        den = sum(row[j] for j, w in enumerate(vocab) if w in wv and row[j] > 0)
        assert np.allclose(X_tr[i], num / den, atol=1e-6)
