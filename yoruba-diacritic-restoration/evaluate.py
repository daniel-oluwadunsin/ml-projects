"""Evaluate saved restoration models on the held-out Yoruba test split."""

import json
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from corpus import load_splits, remove_marks
from restoration import ContextBank, ContextEncoder, load_classical, restore_classical

RESULTS = Path(__file__).resolve().parent / "results"


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def score(gold, predicted):
    edits = characters = correct = words = 0
    for reference, hypothesis in zip(gold, predicted, strict=True):
        for target, result in zip(reference, hypothesis, strict=True):
            target = unicodedata.normalize("NFC", target)
            result = unicodedata.normalize("NFC", result)
            edits += edit_distance(target, result)
            characters += len(target)
            correct += target == result
            words += 1
    return {
        "character_error_rate": edits / characters,
        "word_accuracy": correct / words,
        "character_edits": edits, "reference_characters": characters,
        "correct_words": correct, "words": words,
    }


def evaluate():
    splits, removed = load_splits()
    gold = splits["test"]
    plain = [[remove_marks(word) for word in sentence] for sentence in gold]
    predictions = {
        "unrestored": plain,
        "classical": restore_classical(load_classical(), plain),
        "transformer": ContextBank().restore(ContextEncoder(), plain),
    }
    metrics = {name: score(gold, output) for name, output in predictions.items()}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(
        json.dumps({"removed_duplicate_sentences": removed, "metrics": metrics}, indent=2) + "\n"
    )
    table = pd.DataFrame.from_dict(metrics, orient="index")
    table.to_csv(RESULTS / "metrics.csv", index_label="model")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, metric, title in zip(
        axes, ("character_error_rate", "word_accuracy"),
        ("Character error rate", "Word accuracy"), strict=True,
    ):
        table[metric].plot.bar(ax=ax, color=["#999999", "#4477aa", "#cc6677"], rot=15)
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=160)
    plt.close(fig)
    return table


if __name__ == "__main__":
    print(evaluate().to_string())
