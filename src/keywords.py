"""BM25 keyword scoring, used next to vector search for hybrid retrieval.

Embeddings miss questions whose wording is short or far from the page text
("Where are the vectors stored?" vs "FAISS stores vectors"), while exact terms
like "overlap" or "vectors" still match. Scoring both and fusing the rankings
recovers those chunks without lowering the similarity threshold for everything.
"""

import math
import re
from collections import Counter

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how i if in
    into is it its many much of on or our should so than that the their them then there these they
    this those to was we were what when where which who whom why will with would you your about
    between each used use uses using not no don""".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    """A light suffix stripper so that "vectors" matches "vector" and "stores" matches "stored"."""
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith(("sses", "ches", "shes", "xes")):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        word = word[:-1]
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords, lightly stemmed."""
    return [_stem(token) for token in _TOKEN.findall(text.lower())
            if len(token) > 1 and token not in STOPWORDS]


class BM25:
    """Okapi BM25 over a fixed list of documents."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(tokenize(document)) for document in documents]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.avg_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        document_frequency = Counter(term for counts in self.term_counts for term in counts)
        n = len(documents)
        # The "+1" form of IDF stays positive even for a term found in every document.
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in document_frequency.items()}

    def scores(self, query: str) -> list[float]:
        """Score every document; 0.0 means it shares no keyword with the query."""
        terms = set(tokenize(query))
        results = []
        for counts, length in zip(self.term_counts, self.lengths):
            score = 0.0
            for term in terms:
                frequency = counts.get(term, 0)
                if frequency:
                    norm = self.k1 * (1 - self.b + self.b * length / (self.avg_length or 1))
                    score += self.idf[term] * frequency * (self.k1 + 1) / (frequency + norm)
            results.append(score)
        return results
