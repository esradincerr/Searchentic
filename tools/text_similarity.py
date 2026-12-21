"""Lexical text similarity: TF-IDF vectors and cosine similarity, implemented from scratch.

This module follows the text-to-numbers pipeline from SENG 481 Week 6
("Converting text docs to numbers" and "Similarity Metrics"):

    1. Tokenize   - split text into words
    2. Normalize  - lowercase, strip punctuation
    3. Stop words - drop "the", "is", "a", ...
    4. Base form  - a light rule-based stemmer ("batteries" -> "battery")
    5. Vectorize  - TF-IDF:  tf(t, d) = count(t, d) / length(d)
                             idf(t)   = log(N / df(t))
    6. Compare    - cosine similarity (preferred for documents of different length)
                    and Euclidean distance (shown for comparison)

Searchentic uses these deterministic, offline scores as *signals* (near-duplicate
sources, lexical subtopic coverage, claim/evidence overlap). They measure word
overlap, not meaning, so they never replace the Critic's semantic judgement.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence

# Sparse vector: {term: weight}. Most terms of a vocabulary are absent from a
# document, so a dict is far smaller than a dense vocabulary-sized list.
SparseVector = dict[str, float]

STOP_WORDS: frozenset[str] = frozenset(
    # English
    "a an and are as at be been but by can could did do does for from had has have how "
    "if in into is it its may might more most no not of on or our such than that the "
    "their them then there these they this those to use used using was we were what when "
    "where which while who will with within would you your also between both each other "
    "over under about after before during only very can't via per".split()
    # Turkish
    + "ve veya ile bir bu şu o da de ki için gibi daha en çok olan olarak ise ancak "
    "her hem ne mi mı mu mü değil kadar sonra önce göre ama fakat yani".split()
)

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


# ---------------------------------------------------------------------------
# Steps 1-4: text preprocessing
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Step 2 - Normalize: Unicode NFKC + case folding (handles Turkish 'İ' safely)."""
    text = unicodedata.normalize("NFKC", text)
    # casefold() turns Turkish 'İ' into 'i' + combining dot; map it to plain 'i' first
    return text.replace("İ", "i").casefold()


def stem(token: str) -> str:
    """Step 4 - Base form: a deliberately small English suffix-stripping stemmer."""
    if len(token) <= 4:
        return token
    # 4a. plural forms first: batteries -> battery, processes -> process, findings -> finding
    if token.endswith("ies") and len(token) > 5:
        token = token[:-3] + "y"
    elif token.endswith(("sses", "ches", "shes", "xes")):
        token = token[:-2]
    elif token.endswith("s") and not token.endswith(("ss", "us", "is")) and len(token) > 4:
        token = token[:-1]
    # 4b. then verb endings: finding -> find, detected -> detect
    for suffix in ("ing", "ed"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def tokenize(text: str, *, remove_stop_words: bool = True, use_stemming: bool = True) -> list[str]:
    """Steps 1-4: turn raw text into a list of normalized terms."""
    # Step 1 + 2: split into words after normalization (punctuation is dropped by the regex)
    tokens = _TOKEN_RE.findall(normalize_text(text))
    # Step 3: drop stop words and single characters
    if remove_stop_words:
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    # Step 4: reduce words to a base form
    if use_stemming:
        tokens = [stem(t) for t in tokens]
    return tokens


# ---------------------------------------------------------------------------
# Step 5: TF-IDF vectorization
# ---------------------------------------------------------------------------


class TfidfVectorizer:
    """Learns IDF weights from a corpus and turns documents into TF-IDF vectors.

    Usage mirrors the lecture worked example:

        vectorizer = TfidfVectorizer(smooth_idf=False)
        vectorizer.fit(["the cat sat on the mat", "the dog sat on the log", ...])
        vector = vectorizer.transform("the cat sat on the mat")

    ``smooth_idf=False`` uses the lecture formula idf = log10(N / df), where a term
    present in every document scores 0. ``smooth_idf=True`` (the default) uses the
    scikit-learn style variant idf = ln((1 + N) / (1 + df)) + 1, which keeps shared
    terms slightly positive so tiny corpora (N = 2) still produce useful vectors.
    """

    def __init__(self, *, smooth_idf: bool = True, remove_stop_words: bool = True, use_stemming: bool = True) -> None:
        self.smooth_idf = smooth_idf
        self.remove_stop_words = remove_stop_words
        self.use_stemming = use_stemming
        self.idf: dict[str, float] = {}
        self.n_documents = 0

    def _tokens(self, text: str) -> list[str]:
        return tokenize(text, remove_stop_words=self.remove_stop_words, use_stemming=self.use_stemming)

    def fit(self, documents: Iterable[str]) -> TfidfVectorizer:
        """Count in how many documents each term appears (df) and compute idf."""
        token_sets = [set(self._tokens(doc)) for doc in documents]
        self.n_documents = len(token_sets)
        document_frequency: Counter[str] = Counter()
        for terms in token_sets:
            document_frequency.update(terms)

        n = self.n_documents
        if self.smooth_idf:
            self.idf = {t: math.log((1 + n) / (1 + df)) + 1.0 for t, df in document_frequency.items()}
        else:
            self.idf = {t: math.log10(n / df) for t, df in document_frequency.items()}
        return self

    def transform(self, document: str) -> SparseVector:
        """tf(t, d) * idf(t) for every known term in the document."""
        tokens = self._tokens(document)
        if not tokens:
            return {}
        counts = Counter(tokens)
        length = len(tokens)
        vector: SparseVector = {}
        for term, count in counts.items():
            if term in self.idf:
                tf = count / length
                weight = tf * self.idf[term]
                if weight > 0:
                    vector[term] = weight
        return vector

    def fit_transform(self, documents: Sequence[str]) -> list[SparseVector]:
        self.fit(documents)
        return [self.transform(doc) for doc in documents]


# ---------------------------------------------------------------------------
# Step 6: similarity metrics
# ---------------------------------------------------------------------------


def dot_product(v: SparseVector, w: SparseVector) -> float:
    """v . w = sum_i v_i * w_i (only shared terms contribute)."""
    if len(v) > len(w):
        v, w = w, v
    return sum(weight * w[term] for term, weight in v.items() if term in w)


def norm(v: SparseVector) -> float:
    """||v|| = sqrt(sum_i v_i^2)."""
    return math.sqrt(sum(weight * weight for weight in v.values()))


def cosine_similarity(v: SparseVector, w: SparseVector) -> float:
    """cos(theta) = (v . w) / (||v|| * ||w||); 0.0 when either vector is empty."""
    denominator = norm(v) * norm(w)
    if denominator == 0:
        return 0.0
    return max(0.0, min(1.0, dot_product(v, w) / denominator))


def euclidean_distance(v: SparseVector, w: SparseVector) -> float:
    """d(v, w) = sqrt(sum_i (v_i - w_i)^2). Sensitive to document length, unlike cosine."""
    terms = set(v) | set(w)
    return math.sqrt(sum((v.get(t, 0.0) - w.get(t, 0.0)) ** 2 for t in terms))


# ---------------------------------------------------------------------------
# Helpers used by Searchentic validators and evaluation metrics
# ---------------------------------------------------------------------------


def pairwise_near_duplicates(
    documents: dict[str, str], threshold: float = 0.9
) -> list[tuple[str, str, float]]:
    """Return (id_a, id_b, similarity) for document pairs at or above ``threshold``."""
    ids = [doc_id for doc_id, text in documents.items() if text.strip()]
    if len(ids) < 2:
        return []
    vectorizer = TfidfVectorizer().fit(documents[i] for i in ids)
    vectors = {i: vectorizer.transform(documents[i]) for i in ids}
    pairs: list[tuple[str, str, float]] = []
    for index, id_a in enumerate(ids):
        for id_b in ids[index + 1 :]:
            score = cosine_similarity(vectors[id_a], vectors[id_b])
            if score >= threshold:
                pairs.append((id_a, id_b, round(score, 4)))
    return pairs


def best_match_scores(queries: Sequence[str], corpus: Sequence[str]) -> list[float]:
    """For each query, the highest cosine similarity to any corpus document."""
    if not queries:
        return []
    if not corpus:
        return [0.0 for _ in queries]
    vectorizer = TfidfVectorizer().fit([*corpus, *queries])
    corpus_vectors = [vectorizer.transform(doc) for doc in corpus]
    scores: list[float] = []
    for query in queries:
        q_vec = vectorizer.transform(query)
        scores.append(round(max((cosine_similarity(q_vec, d) for d in corpus_vectors), default=0.0), 4))
    return scores
