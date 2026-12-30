# Multimodal Lost and Found

Report lost or found items with text, an image or a voice recording. The local Streamlit app transcribes speech with Whisper, embeds text and images with CLIP, and ranks reports of the opposite type by cosine similarity. Review decisions are stored in SQLite.

## Measured retrieval results

The benchmark contains 24 paired synthetic reports and 24 candidate items. Each query has one correct candidate. The images are generated illustrations with small rotations and resizing for queries. The descriptions use paraphrases.

| Retrieval method | Recall@1 | Recall@5 | MRR |
|---|---:|---:|---:|
| TF-IDF text | 54.17% | 95.83% | 0.704 |
| CLIP text | 75.00% | 100.00% | 0.875 |
| CLIP image | 95.83% | 100.00% | 0.972 |
| CLIP text and image | 95.83% | 100.00% | 0.979 |

![Retrieval metrics for all four methods](results/comparison.png)

The candidate illustrations are shown below. These are generated benchmark assets, not photographs submitted by users.

![The 24 synthetic benchmark illustrations](results/benchmark_preview.png)

CLIP with both modalities placed 23 of 24 matches first. The image-only method also placed 23 first. The paired image transformations make this a small, favorable test for image retrieval. See [metrics](results/metrics.csv), [individual ranks](results/ranks.csv) and [run metadata](results/run_metadata.json).

## Setup

Use Python 3.12 from this folder. The pinned model downloads require about 750 MB of local storage.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_models.py
streamlit run app.py
~~~

The app stores reports, attachments, embeddings and reviews in `data/items.sqlite3`. Set `LOST_FOUND_DB` to use a different database path. Recordings must be at most 30 seconds; each upload must be at most 10 MB. Images must be at most 25 megapixels.

## Reproduce

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python evaluate.py
jupyter notebook Multimodal_Retrieval_Evaluation.ipynb
~~~

The notebook summarizes the saved rankings and can rerun the benchmark. TF-IDF uses word unigrams and bigrams fitted on candidate descriptions. CLIP encodes query and candidate text and images separately. The combined score uses the cosine similarity of the equally weighted, normalized text and image embeddings. Each report uses whichever modalities are available. Whisper transcribes voice before text embedding.

To exercise transcription and storage with a supplied recording describing a blue water bottle, run:

~~~bash
python verify_flow.py --audio /path/to/recording.wav
~~~

The recorded [voice smoke result](results/voice_smoke.json) used a locally synthesized reading of “A blue water bottle with a screw cap.” Whisper returned the phrase, the matching report ranked first, and the review was saved in a temporary database.

## Models and limitations

The app uses [CLIP ViT Base Patch32](https://huggingface.co/openai/clip-vit-base-patch32) and [Whisper Tiny](https://huggingface.co/openai/whisper-tiny). The [CLIP repository](https://github.com/openai/CLIP/blob/main/LICENSE) uses MIT, and the Whisper model card lists Apache 2.0. The download script pins their revisions. Model weights and the local database are excluded from Git.

The benchmark does not measure performance on real photos, speech recognition accuracy or reports with missing modalities. CLIP can miss fine details and truncates long text. Similarity scores are ranking signals, not probabilities of ownership. The app is a local single-user tool; the SQLite database contains attachments and transcripts in plain storage. Deployment to a shared environment requires access controls and a retention policy.
