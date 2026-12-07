"""Text cleaning used in the thesis, step by step.

Order: remove transcription artefacts, collapse whitespace, shorten elongated characters ("sooooo" -> "soo"),
lowercase, strip punctuation, mask named entities that could identify someone (spaCy), remove English stopwords,
Snowball stemming.
"""
from __future__ import annotations

import re
import string
from collections.abc import Iterable, Sequence
from functools import lru_cache

from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize

# Tokens the speech-to-text system produced on the call recordings that are not English words.
CALL_TRANSCRIPT_ARTEFACTS = ("hwn", "maer", "cyfle", "ystod", "yn")
PII_LABELS = ("PERSON", "GPE", "ORG", "DATE", "EMAIL", "PHONE")

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_stemmer = SnowballStemmer("english")


@lru_cache(maxsize=1)
def _stopwords() -> frozenset[str]:
    return frozenset(stopwords.words("english"))


@lru_cache(maxsize=1)
def _nlp():
    import spacy
    return spacy.load("en_core_web_sm", disable=["tagger", "parser", "lemmatizer", "attribute_ruler"])


def remove_artefacts(text: str, artefacts: Sequence[str]) -> str:
    if not artefacts:
        return text
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, artefacts)) + r")\b", flags=re.IGNORECASE)
    return pattern.sub("", text)


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_elongated(text: str, max_repeats: int = 2) -> str:
    return re.sub(r"(.)\1{2,}", lambda m: m.group(1) * max_repeats, text)


def remove_punctuation(text: str) -> str:
    return text.translate(_PUNCT_TABLE)


def mask_entities(text: str, doc) -> str:
    """Replace each PII entity found by spaCy with its label, longest spans first."""
    ents = sorted((e for e in doc.ents if e.label_ in PII_LABELS), key=lambda e: len(e.text), reverse=True)
    for ent in ents:
        text = text.replace(ent.text, ent.label_)
    return text


def _before_ner(text: str, artefacts: Sequence[str]) -> str:
    text = remove_artefacts(str(text), artefacts)
    text = normalize_whitespace(text)
    text = normalize_elongated(text)
    return remove_punctuation(text.lower())


def _after_ner(text: str, stem: bool) -> str:
    tokens = [t for t in word_tokenize(text) if t not in _stopwords()]
    if stem:
        tokens = [_stemmer.stem(t) for t in tokens]
    return normalize_whitespace(" ".join(tokens))


def clean_texts(texts: Iterable[str], artefacts: Sequence[str] = (), mask_pii: bool = True,
                stem: bool = True, batch_size: int = 256) -> list[str]:
    """Run the full cleaning on many texts. spaCy runs in batches, which is much faster than one call per text.

    As in the thesis, entity masking runs after lowercasing and punctuation removal. spaCy finds far fewer
    entities in lowercased text, so on clean, cased input it would be better to mask first (see README).
    """
    stage1 = [_before_ner(t, artefacts) for t in texts]
    if mask_pii:
        stage1 = [mask_entities(t, doc) for t, doc in zip(stage1, _nlp().pipe(stage1, batch_size=batch_size))]
    return [_after_ner(t, stem) for t in stage1]


def clean_text(text: str, **kwargs) -> str:
    return clean_texts([text], **kwargs)[0]
