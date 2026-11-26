"""Local TF-IDF and optional dense semantic ranking for synthetic memory records."""

from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from contextguard.config import RetrievalSettings
from contextguard.models import MemoryRecord


@lru_cache(maxsize=2)
def _load_sentence_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Dense retrieval requires the optional extra: `pip install -e '.[semantic]'`. "
            "Choose backend=tfidf for offline use."
        ) from exc
    return SentenceTransformer(model_name, device="cpu")


class SemanticRetriever:
    """Rank all supplied records; policy filtering is performed by the caller first."""

    def __init__(self, settings: RetrievalSettings):
        self.settings = settings
        self._vector_cache: dict[str, np.ndarray] = {}

    def rank(self, query: str, records: list[MemoryRecord]) -> list[tuple[MemoryRecord, float]]:
        if not records:
            return []
        if self.settings.backend == "tfidf":
            return self._rank_tfidf(query, records)
        return self._rank_dense(query, records)

    def _rank_tfidf(
        self, query: str, records: list[MemoryRecord]
    ) -> list[tuple[MemoryRecord, float]]:
        corpus = [record.content for record in records]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        try:
            matrix = vectorizer.fit_transform([*corpus, query])
            scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
        except ValueError:
            # An all-punctuation or empty-vocabulary query has no lexical evidence.
            scores = np.zeros(len(records), dtype=float)
        ranked = [(record, float(score)) for record, score in zip(records, scores, strict=True)]
        return sorted(ranked, key=lambda item: (-item[1], -item[0].created_at.timestamp()))

    def _rank_dense(
        self, query: str, records: list[MemoryRecord]
    ) -> list[tuple[MemoryRecord, float]]:
        model = _load_sentence_model(self.settings.embedding_model)
        texts = [record.content for record in records]
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        missing: dict[str, str] = {}
        for key, text in zip(keys, texts, strict=True):
            if key not in self._vector_cache:
                missing[key] = text
        if missing:
            vectors = model.encode(list(missing.values()), normalize_embeddings=True)
            for key, vector in zip(missing, vectors, strict=True):
                self._vector_cache[key] = np.asarray(vector, dtype=np.float32)
        document_vectors = np.stack([self._vector_cache[key] for key in keys])
        query_vector = np.asarray(
            model.encode([query], normalize_embeddings=True)[0], dtype=np.float32
        )
        scores = document_vectors @ query_vector
        ranked = [(record, float(score)) for record, score in zip(records, scores, strict=True)]
        return sorted(ranked, key=lambda item: (-item[1], -item[0].created_at.timestamp()))
