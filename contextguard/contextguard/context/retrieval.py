"""Local TF-IDF and optional dense semantic ranking for synthetic memory records."""

from __future__ import annotations

import hashlib
import json
import math
import re
from functools import lru_cache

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
        self._vector_cache: dict[str, tuple[float, ...]] = {}
        self._tfidf_cache: dict[str, tuple[dict[str, float], list[dict[str, float]]]] = {}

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
        cache_key = hashlib.sha256(
            json.dumps(
                [(record.record_id, record.content) for record in records],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        try:
            if cache_key not in self._tfidf_cache:
                self._tfidf_cache[cache_key] = self._fit_tfidf(corpus)
            idf, document_vectors = self._tfidf_cache[cache_key]
            query_vector = self._tfidf_vector(query, idf)
            scores = [
                sum(weight * vector.get(term, 0.0) for term, weight in query_vector.items())
                for vector in document_vectors
            ]
        except (ValueError, ZeroDivisionError):
            # An all-punctuation or out-of-vocabulary query has no lexical evidence.
            scores = [0.0] * len(records)
        ranked = [(record, float(score)) for record, score in zip(records, scores, strict=True)]
        return sorted(ranked, key=lambda item: (-item[1], -item[0].created_at.timestamp()))

    @staticmethod
    def _terms(text: str) -> list[str]:
        tokens = re.findall(r"\w+", text.casefold(), flags=re.UNICODE)
        return [
            *tokens,
            *(f"{left} {right}" for left, right in zip(tokens, tokens[1:], strict=False)),
        ]

    @classmethod
    def _fit_tfidf(cls, corpus: list[str]) -> tuple[dict[str, float], list[dict[str, float]]]:
        from collections import Counter

        term_counts = [Counter(cls._terms(text)) for text in corpus]
        document_frequency: Counter[str] = Counter()
        for counts in term_counts:
            document_frequency.update(counts.keys())
        doc_count = len(corpus)
        idf = {
            term: math.log((1 + doc_count) / (1 + frequency)) + 1.0
            for term, frequency in document_frequency.items()
        }
        vectors = [cls._normalise_counts(counts, idf) for counts in term_counts]
        return idf, vectors

    @classmethod
    def _tfidf_vector(cls, text: str, idf: dict[str, float]) -> dict[str, float]:
        from collections import Counter

        return cls._normalise_counts(Counter(cls._terms(text)), idf)

    @staticmethod
    def _normalise_counts(counts, idf: dict[str, float]) -> dict[str, float]:
        weights = {
            term: (1.0 + math.log(count)) * idf[term]
            for term, count in counts.items()
            if count > 0 and term in idf
        }
        norm = math.sqrt(sum(weight * weight for weight in weights.values()))
        return {term: weight / norm for term, weight in weights.items()} if norm else {}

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
                self._vector_cache[key] = tuple(float(value) for value in vector)
        document_vectors = [self._vector_cache[key] for key in keys]
        query_vector = tuple(
            float(value) for value in model.encode([query], normalize_embeddings=True)[0]
        )
        scores = [
            sum(
                value * query_value for value, query_value in zip(vector, query_vector, strict=True)
            )
            for vector in document_vectors
        ]
        ranked = [(record, float(score)) for record, score in zip(records, scores, strict=True)]
        return sorted(ranked, key=lambda item: (-item[1], -item[0].created_at.timestamp()))
