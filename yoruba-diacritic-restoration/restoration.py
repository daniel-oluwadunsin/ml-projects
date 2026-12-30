"""Character classifier and frozen transformer context retrieval for Yoruba."""

from collections import Counter, defaultdict
from pathlib import Path
import unicodedata

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from corpus import remove_marks
from download_model import MODEL_DIR

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "models"
SEED = 42


def graphemes(text: str) -> list[str]:
    """Keep each base character together with its combining marks."""
    groups = []
    for char in unicodedata.normalize("NFD", text):
        if unicodedata.combining(char) and groups:
            groups[-1] += char
        else:
            groups.append(char)
    return [unicodedata.normalize("NFC", group) for group in groups]


def char_features(words: list[str], word_index: int, char_index: int) -> dict:
    chars = graphemes(words[word_index])
    word = words[word_index].lower()
    features = {
        "bias": 1.0,
        "word": word,
        "prefix": word[:3],
        "suffix": word[-3:],
        "position": char_index,
        "length": len(chars),
        "upper": words[word_index].isupper(),
    }
    for offset in range(-3, 4):
        position = char_index + offset
        features[f"char{offset:+d}"] = (
            chars[position].lower() if 0 <= position < len(chars) else "<boundary>"
        )
    for offset in (-2, -1, 1, 2):
        position = word_index + offset
        features[f"word{offset:+d}"] = (
            words[position].lower() if 0 <= position < len(words) else "<boundary>"
        )
    return features


def int32_indices(matrix):
    """Use the sparse index type required by the SGD solver."""
    matrix = matrix.tocsr(copy=True)
    matrix.indices = matrix.indices.astype("int32")
    matrix.indptr = matrix.indptr.astype("int32")
    return matrix


def train_classical(sentences: list[list[str]]):
    features, labels = [], []
    for sentence in sentences:
        plain = [remove_marks(word) for word in sentence]
        for wi, word in enumerate(sentence):
            target = graphemes(word)
            for ci, char in enumerate(graphemes(plain[wi])):
                if char.isalpha():
                    features.append(char_features(plain, wi, ci))
                    labels.append(target[ci].lower())
    model = make_pipeline(
        DictVectorizer(),
        FunctionTransformer(int32_indices, accept_sparse=True),
        SGDClassifier(loss="log_loss", alpha=0.0001, max_iter=30, random_state=SEED),
    )
    return model.fit(features, labels)


def restore_classical(model, sentences: list[list[str]]) -> list[list[str]]:
    output = [[graphemes(word) for word in sentence] for sentence in sentences]
    features, locations, bases = [], [], []
    for si, sentence in enumerate(sentences):
        plain = [remove_marks(word) for word in sentence]
        for wi, word in enumerate(sentence):
            for ci, char in enumerate(graphemes(word)):
                if char.isalpha() and char == remove_marks(char):
                    features.append(char_features(plain, wi, ci))
                    locations.append((si, wi, ci))
                    bases.append(char.lower())
    if features:
        classes = model.classes_
        allowed = {
            base: [i for i, label in enumerate(classes) if remove_marks(label) == base]
            for base in set(bases)
        }
        for location, base, probabilities in zip(
            locations, bases, model.predict_proba(features), strict=True
        ):
            candidates = allowed[base]
            if candidates:
                best = classes[candidates[int(np.argmax(probabilities[candidates]))]]
                si, wi, ci = location
                if output[si][wi][ci].isupper():
                    best = best.upper()
                output[si][wi][ci] = best
    return [["".join(word) for word in sentence] for sentence in output]


class ContextEncoder:
    """Extract mean subword embeddings from a frozen AfroXLMR encoder."""

    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(4)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_DIR, use_fast=True, local_files_only=True
        )
        self.model = AutoModel.from_pretrained(
            MODEL_DIR, local_files_only=True, add_pooling_layer=False
        ).eval()

    def encode(self, sentences: list[list[str]]) -> list[np.ndarray]:
        # Bound sequence length while keeping nearby words in the same context.
        chunks = [
            (si, start, words[start:start + 32])
            for si, words in enumerate(sentences)
            for start in range(0, len(words), 32)
        ]
        vectors = [[] for _ in sentences]
        for start in range(0, len(chunks), 16):
            batch = chunks[start:start + 16]
            words = [chunk[2] for chunk in batch]
            encoded = self.tokenizer(
                words, is_split_into_words=True, padding=True, truncation=False,
                return_tensors="pt",
            )
            if encoded["input_ids"].shape[1] > 512:
                raise ValueError("A text segment exceeds the encoder's token limit.")
            with self.torch.inference_mode():
                hidden = self.model(**encoded).last_hidden_state.numpy()
            for row, (si, _, chunk) in enumerate(batch):
                positions = defaultdict(list)
                for token_index, word_index in enumerate(encoded.word_ids(batch_index=row)):
                    if word_index is not None:
                        positions[word_index].append(token_index)
                for wi in range(len(chunk)):
                    indices = positions[wi]
                    if not indices:
                        vectors[si].append(np.zeros(hidden.shape[-1], dtype=np.float32))
                        continue
                    vector = hidden[row, indices].mean(axis=0)
                    vectors[si].append(vector / max(float(np.linalg.norm(vector)), 1e-12))
        return [np.asarray(words, dtype=np.float32) for words in vectors]


def train_context_bank(encoder: ContextEncoder, sentences: list[list[str]]):
    plain = [[remove_marks(word).lower() for word in sentence] for sentence in sentences]
    vectors = encoder.encode(plain)
    keys, targets, rows = [], [], []
    for words, originals, embeddings in zip(plain, sentences, vectors, strict=True):
        for word, target, vector in zip(words, originals, embeddings, strict=True):
            if not np.isfinite(vector).all() or not np.any(vector):
                continue
            keys.append(word)
            targets.append(target.lower())
            rows.append(vector)
    np.savez(ARTIFACTS / "context_bank.npz", words=keys, targets=targets, vectors=rows)


class ContextBank:
    """Choose among observed spellings using nearest contextual embeddings."""

    def __init__(self, path: Path = ARTIFACTS / "context_bank.npz"):
        with np.load(path, allow_pickle=False) as data:
            self.words = data["words"]
            self.targets = data["targets"]
            self.vectors = data["vectors"]
        self.indices = defaultdict(list)
        for index, word in enumerate(self.words):
            self.indices[word].append(index)

    def restore(self, encoder: ContextEncoder, sentences: list[list[str]]) -> list[list[str]]:
        plain = [[remove_marks(word).lower() for word in sentence] for sentence in sentences]
        vectors = encoder.encode(plain)
        output = []
        for sentence, keys, embeddings in zip(sentences, plain, vectors, strict=True):
            restored = []
            for original, key, vector in zip(sentence, keys, embeddings, strict=True):
                indices = self.indices.get(key, [])
                if not indices or not np.any(vector) or remove_marks(original) != original:
                    restored.append(original)
                    continue
                candidates = self.targets[indices]
                similarities = self.vectors[indices] @ vector
                counts = Counter(candidates)
                scores = [
                    float(similarities[candidates == candidate].max())
                    + 0.02 * np.log1p(counts[candidate])
                    for candidate in counts
                ]
                best = list(counts)[int(np.argmax(scores))]
                if original.isupper():
                    best = best.upper()
                elif original.istitle():
                    best = best.title()
                restored.append(best)
            output.append(restored)
        return output


def save_classical(model):
    joblib.dump(model, ARTIFACTS / "classical.joblib")


def load_classical():
    return joblib.load(ARTIFACTS / "classical.joblib")
