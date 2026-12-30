"""Train and evaluate the MasakhaPOS CRF baseline on official splits."""

import json
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn_crfsuite import CRF

from corpus import HASHES, REVISION, load_split, remove_marks

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"


def word_features(words: list[str], index: int) -> dict:
    """Use the current word, two words on each side, affixes and shape."""
    features = {}
    for offset in range(-2, 3):
        position = index + offset
        prefix = f"{offset:+d}:"
        if position < 0:
            features[prefix + "begin"] = True
            continue
        if position >= len(words):
            features[prefix + "end"] = True
            continue
        word = words[position]
        lower = word.lower()
        features.update({
            prefix + "word": word,
            prefix + "lower": lower,
            prefix + "length": len(word),
            prefix + "upper": word.isupper(),
            prefix + "title": word.istitle(),
            prefix + "digit": word.isdigit(),
            prefix + "punctuation": all(unicodedata.category(c).startswith("P") for c in word),
        })
        for size in (1, 2, 3):
            features[f"{prefix}prefix{size}"] = lower[:size]
            features[f"{prefix}suffix{size}"] = lower[-size:]
    features["BOS"] = index == 0
    features["EOS"] = index == len(words) - 1
    return features


def prepare(sentences, strip=False):
    features, labels = [], []
    for sentence in sentences:
        words = [remove_marks(word) if strip else word for word, _ in sentence]
        features.append([word_features(words, i) for i in range(len(words))])
        labels.append([tag for _, tag in sentence])
    return features, labels


def flatten(sequences):
    return [item for sequence in sequences for item in sequence]


def save_evaluation(name, gold, predictions):
    truth, predicted = flatten(gold), flatten(predictions)
    tags = sorted(set(truth) | set(predicted))
    report = classification_report(truth, predicted, labels=tags, output_dict=True, zero_division=0)
    pd.DataFrame([{"tag": tag, **report[tag]} for tag in tags]).to_csv(
        RESULTS / f"{name}_tags.csv", index=False
    )
    matrix = confusion_matrix(truth, predicted, labels=tags)
    pd.DataFrame(matrix, index=tags, columns=tags).to_csv(RESULTS / f"{name}_confusion.csv")
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=np.arange(len(tags)), yticks=np.arange(len(tags)),
           xticklabels=tags, yticklabels=tags, xlabel="Predicted tag", ylabel="Gold tag",
           title=f"{name.replace('_', ' ')} confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
    fig.colorbar(image, ax=ax, label="Tokens")
    fig.tight_layout()
    fig.savefig(RESULTS / f"{name}_confusion.png", dpi=150)
    plt.close(fig)
    return {"accuracy": float(accuracy_score(truth, predicted)), "tokens": len(truth)}


def run_experiment():
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    results = {}
    for language, strip in (("yor", False), ("hau", False), ("yor", True)):
        name = f"{language}_{'stripped' if strip else 'original'}"
        train_x, train_y = prepare(load_split(language, "train"), strip)
        test_sentences = load_split(language, "test")
        test_x, test_y = prepare(test_sentences, strip)
        model = CRF(
            algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100,
            all_possible_transitions=True, model_filename=str(MODELS / f"{name}.crfsuite"),
        )
        model.fit(train_x, train_y)
        results[name] = save_evaluation(name, test_y, model.predict(test_x))
        if language == "yor" and not strip:
            stripped_x, _ = prepare(test_sentences, strip=True)
            results["yor_test_stripped"] = save_evaluation(
                "yor_test_stripped", test_y, model.predict(stripped_x)
            )
    metadata = {
        "source_revision": REVISION, "source_sha256": HASHES,
        "parameters": {"algorithm": "lbfgs", "c1": 0.1, "c2": 0.1,
                       "max_iterations": 100, "all_possible_transitions": True},
        "published_accuracy": {"yor": 0.920, "hau": 0.898},
        "results": results,
    }
    (RESULTS / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return results


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
