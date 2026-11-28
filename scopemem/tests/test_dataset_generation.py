from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from scopemem.evaluation.generate_dataset import CATEGORIES, build_datasets, validate_all

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_committed_synthetic_dataset_has_requested_counts() -> None:
    counts = validate_all()

    assert counts["evaluation_conversations"] == 40
    assert counts["development_conversations"] == 8
    assert counts["evaluation_user_turns"] == 280
    assert counts["evaluation_annotations"] == 280


def test_each_evaluation_category_has_five_conversations() -> None:
    evaluation, _ = build_datasets()
    counts = Counter(conversation.category for conversation in evaluation)

    assert set(counts) == set(CATEGORIES)
    assert set(counts.values()) == {5}


def test_development_dialogues_are_separate_from_final_evaluation_dialogues() -> None:
    evaluation, development = build_datasets()
    evaluation_text = {
        message.content
        for conversation in evaluation
        for message in conversation.messages
        if message.role == "user"
    }
    development_text = {
        message.content
        for conversation in development
        for message in conversation.messages
        if message.role == "user"
    }

    assert evaluation_text.isdisjoint(development_text)


def test_scholarship_sample_is_opt_in_input_without_gold_labels() -> None:
    sample = json.loads((PROJECT_ROOT / "data" / "samples" / "scholarship.json").read_text())

    assert len(sample["user_turns"]) == 8
    assert "annotations" not in sample
    assert sample["title"] == "Scholarship email scope walkthrough"
