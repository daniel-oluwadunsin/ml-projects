"""Local TF-IDF retrieval with deterministic ordering and context budgets."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from scopemem.models import MessageRecord


@dataclass(frozen=True)
class RetrievedContext:
    message_ids: list[str]
    lines: list[str]
    scores: dict[str, float]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def retrieve_similar_messages(
    messages: list[MessageRecord], query: str, *, top_k: int = 5
) -> RetrievedContext:
    candidates = [message for message in messages if message.content.strip()]
    if not candidates or not query.strip() or top_k <= 0:
        return RetrievedContext(message_ids=[], lines=[], scores={})
    corpus = [message.content for message in candidates]
    try:
        matrix = TfidfVectorizer(ngram_range=(1, 2), stop_words="english").fit_transform(
            [*corpus, query]
        )
        raw_scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    except ValueError:
        return RetrievedContext(message_ids=[], lines=[], scores={})
    ranked = sorted(
        zip(candidates, raw_scores, strict=True),
        key=lambda item: (-float(item[1]), item[0].turn_index, item[0].message_id),
    )[:top_k]
    selected = [message for message, score in ranked if score > 0]
    scores = {message.message_id: float(score) for message, score in ranked if score > 0}
    return RetrievedContext(
        message_ids=[message.message_id for message in selected],
        lines=[f"[{message.message_id}] {message.role}: {message.content}" for message in selected],
        scores=scores,
    )


def apply_character_budget(context: RetrievedContext, max_characters: int) -> RetrievedContext:
    if max_characters <= 0 or not context.text:
        return RetrievedContext(message_ids=[], lines=[], scores={})
    selected_ids: list[str] = []
    lines: list[str] = []
    remaining = max_characters
    for line, message_id in zip(context.lines, context.message_ids, strict=True):
        separator = 1 if lines else 0
        available = remaining - separator
        if available <= 0:
            break
        truncated = line[:available]
        lines.append(truncated)
        selected_ids.append(message_id)
        remaining -= len(truncated) + separator
        if len(truncated) < len(line):
            break
    return RetrievedContext(
        message_ids=selected_ids,
        lines=lines,
        scores={key: value for key, value in context.scores.items() if key in selected_ids},
    )
