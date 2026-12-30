"""Compare text retrieval and CLIP retrieval on the paired synthetic benchmark."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from encoders import ClipEncoder, fuse
from fixtures import benchmark_items

RESULTS = Path(__file__).resolve().parent / "results"


def rank_metrics(scores, ids):
    ranks = []
    for row, correct_id in zip(scores, ids, strict=True):
        order = np.argsort(-row, kind="stable")
        rank = next(i for i, candidate in enumerate(order, 1) if ids[candidate] == correct_id)
        ranks.append(rank)
    ranks = np.asarray(ranks)
    return ranks, {
        "recall_at_1": float(np.mean(ranks <= 1)),
        "recall_at_5": float(np.mean(ranks <= 5)),
        "mrr": float(np.mean(1 / ranks)),
    }


def preview(items):
    canvas = Image.new("RGB", (6 * 150, 4 * 172), "white")
    draw = ImageDraw.Draw(canvas)
    for index, item in enumerate(items):
        x, y = (index % 6) * 150, (index // 6) * 172
        canvas.paste(item["found_image"].resize((142, 142)), (x + 4, y + 4))
        draw.text((x + 5, y + 148), f'{item["id"]}. {item["color"]} {item["category"]}', fill="black")
    canvas.save(RESULTS / "benchmark_preview.png")


def run_evaluation():
    items = benchmark_items()
    ids = [item["id"] for item in items]
    found = [item["found_text"] for item in items]
    lost = [item["lost_text"] for item in items]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    found_tfidf = tfidf.fit_transform(found)
    scores = {"tfidf_text": cosine_similarity(tfidf.transform(lost), found_tfidf)}

    clip = ClipEncoder()
    found_text, lost_text = clip.texts(found), clip.texts(lost)
    found_image = clip.images([item["found_image"] for item in items])
    lost_image = clip.images([item["lost_image"] for item in items])
    scores["clip_text"] = cosine_similarity(lost_text, found_text)
    scores["clip_image"] = cosine_similarity(lost_image, found_image)
    scores["clip_multimodal"] = cosine_similarity(
        [fuse(pair) for pair in zip(lost_text, lost_image, strict=True)],
        [fuse(pair) for pair in zip(found_text, found_image, strict=True)],
    )
    metrics, rankings = [], []
    for method, matrix in scores.items():
        ranks, values = rank_metrics(matrix, ids)
        metrics.append({"method": method, **values})
        rankings.extend({"method": method, "item_id": item, "rank": int(rank)}
                        for item, rank in zip(ids, ranks, strict=True))
    RESULTS.mkdir(exist_ok=True)
    table = pd.DataFrame(metrics)
    table.to_csv(RESULTS / "metrics.csv", index=False)
    pd.DataFrame(rankings).to_csv(RESULTS / "ranks.csv", index=False)
    (RESULTS / "run_metadata.json").write_text(json.dumps({
        "queries": len(ids), "candidates": len(ids), "data": "synthetic paired illustrations",
        "clip_model": "openai/clip-vit-base-patch32",
        "clip_revision": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        "fusion": "equal mean of normalized text and image vectors, then normalize",
        "tfidf": "word unigrams and bigrams, sublinear term frequency",
    }, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    table.set_index("method")[["recall_at_1", "recall_at_5", "mrr"]].plot.bar(ax=ax, rot=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Paired retrieval on synthetic reports")
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=160)
    plt.close(fig)
    preview(items)
    return table


if __name__ == "__main__":
    print(run_evaluation().to_string(index=False))
