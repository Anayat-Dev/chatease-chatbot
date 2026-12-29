"""
nlp/semantic.py
Meaning-based similarity with pretrained word vectors.

TF-IDF only sees shared letters and words, so "quicker shipping" and "fast delivery"
look unrelated to it. Word vectors place words with similar meaning close together.

  sentence vector : TF-IDF-style weighted average of the word vectors
  alignment       : for every word, its most similar word in the other text (both ways)

Vectors: 30,000 common English words (300 dimensions, stored as 8-bit integers) taken from
spaCy's en_core_web_md 3.8 package, whose vector table is released under CC0.
"""
from pathlib import Path

import numpy as np

VECTOR_PATH = Path(__file__).resolve().parent.parent / "data" / "word_vectors.npz"


class WordVectors:
    def __init__(self, path=VECTOR_PATH):
        with np.load(path, allow_pickle=False) as data:
            self.row_of = dict(zip(data["words"].tolist(), data["row"].tolist()))
            matrix = data["vec"].astype(np.float32)
        self.matrix = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9)

    def __contains__(self, word):
        return word in self.row_of

    def words(self):
        return self.row_of.keys()

    def get(self, word):
        row = self.row_of.get(word)
        return None if row is None else self.matrix[row]


class SemanticIndex:
    """Holds every FAQ phrasing as weighted word vectors and scores a query against all."""

    def __init__(self, vectors, token_lists):
        self.vectors = vectors
        n_docs = len(token_lists)
        doc_freq = {}
        for tokens in token_lists:
            for t in set(tokens):
                doc_freq[t] = doc_freq.get(t, 0) + 1
        self.idf = {t: np.log((1 + n_docs) / (1 + n)) + 1 for t, n in doc_freq.items()}
        self.default_idf = float(np.log(1 + n_docs) + 1)      # word never seen in the FAQs

        encoded = [self._encode(tokens) for tokens in token_lists]
        self.doc_vecs = np.concatenate([v for v, _ in encoded])
        self.doc_weights = np.concatenate([w for _, w in encoded])
        lengths = [len(w) for _, w in encoded]
        self.starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        self.doc_totals = np.add.reduceat(self.doc_weights, self.starts)
        sentence = np.add.reduceat(self.doc_vecs * self.doc_weights[:, None], self.starts)
        self.mean = sentence.mean(axis=0) / (np.linalg.norm(sentence.mean(axis=0)) + 1e-9)

    def _normalise(self, m):
        m = m - (m @ self.mean)[:, None] * self.mean          # remove what all FAQs share
        return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)

    def _encode(self, tokens):
        """-> (vectors, weights). Unknown words keep a zero vector, so they lower the score."""
        vecs = np.zeros((max(len(tokens), 1), self.vectors.matrix.shape[1]), dtype=np.float32)
        weights = np.full(len(vecs), 1e-6, dtype=np.float32)
        for i, t in enumerate(tokens):
            v = self.vectors.get(t)
            if v is not None:
                vecs[i] = v
            weights[i] = self.idf.get(t, self.default_idf)
        return vecs, weights

    def sentence(self, tokens):
        """Normalised sentence vector, shape (1, 300)."""
        vecs, weights = self._encode(tokens)
        return self._normalise((vecs * weights[:, None]).sum(axis=0, keepdims=True))

    def alignment(self, tokens):
        """How well the words of the query and of each FAQ phrasing pair up (0-1)."""
        if not tokens:
            return np.zeros(len(self.starts))
        q, qw = self._encode(tokens)
        sims = np.clip(q @ self.doc_vecs.T, 0, 1)             # query words x all FAQ words
        best_for_query = np.maximum.reduceat(sims, self.starts, axis=1)
        forward = (best_for_query * qw[:, None]).sum(axis=0) / qw.sum()
        backward = (np.add.reduceat(sims.max(axis=0) * self.doc_weights, self.starts)
                    / self.doc_totals)
        return 2 * forward * backward / (forward + backward + 1e-9)
