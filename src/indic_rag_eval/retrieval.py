"""Retrievers. Each one ranks every passage for a query, best first."""

import math
import re
import unicodedata
from collections import Counter
from typing import Protocol

import numpy as np

from .corpus import Passage

# Python's \w leaves out Indic vowel signs, so "પાણી" would split into broken pieces.
# The two ranges keep whole Devanagari and Gujarati words together.
_TOKEN = re.compile(r"[\w\u0900-\u0963\u0966-\u097F\u0A80-\u0AFF]+")

DENSE_MODEL = "intfloat/multilingual-e5-large"


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(unicodedata.normalize("NFC", text).lower())


class Retriever(Protocol):
    def rank(self, query: str) -> list[str]:
        """Return passage ids, best first. Passages with no evidence are left out."""
        ...


class BM25:
    """Keyword search. It can only match words that appear in the passages."""

    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75):
        self.ids = [p.id for p in passages]
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(f"{p.title} {p.text}")) for p in passages]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.mean_length = sum(self.lengths) / len(self.lengths)
        self.document_frequency = Counter(term for c in self.counts for term in c)

    def _idf(self, term: str) -> float:
        n = self.document_frequency[term]
        return math.log(1 + (len(self.ids) - n + 0.5) / (n + 0.5))

    def _score(self, terms: list[str], i: int) -> float:
        norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.mean_length)
        total = 0.0
        for term in terms:
            tf = self.counts[i][term]
            if tf:
                total += self._idf(term) * tf * (self.k1 + 1) / (tf + norm)
        return total

    def rank_terms(self, terms: list[str]) -> list[str]:
        scored = [(self._score(terms, i), pid) for i, pid in enumerate(self.ids)]
        return [pid for score, pid in sorted(scored, key=lambda s: (-s[0], s[1])) if score > 0]

    def rank(self, query: str) -> list[str]:
        return self.rank_terms(tokenize(query))


class GlossaryBM25:
    """BM25 after adding English terms for the Hindi and Gujarati words it recognises.

    Matching is by prefix, because both languages add endings to a stem
    (પાણી, પાણીની, પાણીના). Prefixes also cause false matches; see the README.
    """

    def __init__(self, passages: list[Passage], glossary: dict[str, list[str]]):
        self.bm25 = BM25(passages)
        self.glossary = {unicodedata.normalize("NFC", k): v for k, v in glossary.items()}

    def expand(self, query: str) -> list[str]:
        terms = tokenize(query)
        normalised = " ".join(terms)
        added = []
        for stem, english in self.glossary.items():
            # The leading space makes this a match at the start of a word.
            if f" {stem}" in f" {normalised}":
                added.extend(e for e in english if e not in added)
        return terms + added

    def rank(self, query: str) -> list[str]:
        return self.bm25.rank_terms(self.expand(query))


class Dense:
    """Multilingual embeddings: similar meanings are close even across languages."""

    def __init__(self, passages: list[Passage], model_name: str = DENSE_MODEL):
        try:
            from fastembed import TextEmbedding
        except ImportError as error:
            raise RuntimeError('Dense retrieval needs: pip install -e ".[dense]"') from error
        self.ids = [p.id for p in passages]
        self.model = TextEmbedding(model_name)
        # E5 models are trained with these "passage:" and "query:" prefixes.
        self.vectors = self._embed([f"passage: {p.title}. {p.text}" for p in passages])

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(list(self.model.embed(texts)))
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def rank(self, query: str) -> list[str]:
        similarity = self.vectors @ self._embed([f"query: {query}"])[0]
        return [self.ids[i] for i in np.argsort(-similarity, kind="stable")]


class Hybrid:
    """Reciprocal rank fusion: add 1 / (k + rank) from each retriever."""

    def __init__(self, retrievers: list[Retriever], k: int = 60):
        self.retrievers, self.k = retrievers, k

    def rank(self, query: str) -> list[str]:
        scores: Counter = Counter()
        for retriever in self.retrievers:
            for position, pid in enumerate(retriever.rank(query), start=1):
                scores[pid] += 1 / (self.k + position)
        return sorted(scores, key=lambda pid: (-scores[pid], pid))
