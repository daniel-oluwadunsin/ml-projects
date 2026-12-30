# Yoruba Diacritic Restoration

Restore Yoruba tone marks and underdots with a character classifier or a contextual transformer. The Streamlit app highlights changed words and preserves the input's punctuation and spacing.

## Measured results

The official MasakhaPOS Yoruba test split contains 17,334 words after removing repeated unmarked sentences. Lower character error rate (CER) is better.

| Method | CER | Word accuracy |
|---|---:|---:|
| Unrestored input | 44.39% | 21.11% |
| Character classifier | 11.85% | 74.39% |
| AfroXLMR context retrieval | 10.08% | 81.00% |

![Character error rate and word accuracy on the held-out test split](results/comparison.png)

The transformer method improved word accuracy by 6.61 percentage points over the character classifier in this experiment. It uses a frozen pretrained encoder and a bank of training contexts. It is not a fine-tuned language model. Full counts are in [metrics.json](results/metrics.json).

## Setup

Use Python 3.12 from this folder. The model download is about 1 GB and CPU training and evaluation can take several minutes.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_model.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python train.py
streamlit run app.py
~~~

To evaluate saved artifacts again:

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python evaluate.py
jupyter notebook Yoruba_Restoration_Evaluation.ipynb
~~~

The corpus downloads automatically with SHA-256 verification. Model weights, the context bank and the trained classifier remain in the local `models/` directory and are excluded from Git.

## Method

The source is the Yoruba portion of [MasakhaPOS](https://github.com/masakhane-io/masakhane-pos), pinned to commit `376f4161f0425584d4bd7664122b56fa026926d3`. The official splits are retained. NFC normalization and NFD mark removal create synthetic inputs. Sentences with identical unmarked text are removed in train, development, test order, including duplicates within each split. This removed 6, 1 and 4 sentences respectively. The models use only the training split; development data is not used for tuning.

The classical model is a linear SGD classifier with log loss. It predicts each letter's marked form from nearby characters, position, word shape and neighboring words. Predictions are restricted to observed forms of the same base letter. The transformer method uses frozen [AfroXLMR](https://huggingface.co/Davlan/afro-xlmr-base) embeddings. For each unmarked word, it scores spellings seen in training by their closest contextual embedding plus a small log frequency prior. Unseen words are returned unchanged. The model revision is `25f27299c247a6b73a767bd82d12444138b19337`.

CER is the sum of NFC code point edit distances divided by the number of reference characters, calculated within words and excluding spaces. Word accuracy is the fraction of words that exactly match the reference, including case and punctuation. The notebook reads the saved results and can rerun evaluation.

## Limitations and attribution

Synthetic removal does not capture all typing errors or code switching. The context bank cannot restore spellings absent from training. The pretrained model may have encountered related text during pretraining; its full training overlap is unknown. The evaluation covers one corpus and does not establish performance on other domains.

MasakhaPOS is distributed under CC BY-NC 4.0; underlying news sources have their own terms. See the [dataset repository](https://github.com/masakhane-io/masakhane-pos) and [Dione et al., ACL 2023](https://aclanthology.org/2023.acl-long.609/). The AfroXLMR model card lists the MIT license. Raw corpus data and model weights are downloaded locally.
