"""Download the NLTK and spaCy resources the cleaning step needs."""
from __future__ import annotations

import subprocess
import sys

import nltk

for resource in ("stopwords", "punkt", "punkt_tab"):
    nltk.download(resource, quiet=True)
subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
