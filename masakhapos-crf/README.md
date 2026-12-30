# MasakhaPOS CRF

This project reproduces the conditional random field baseline described by Dione et al. for Yoruba and Hausa. It also measures the effect of removing Yoruba diacritics during training and testing.

## Run

Use Python 3.12 from this folder.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py
jupyter notebook MasakhaPOS_CRF.ipynb
~~~

The experiment downloads the pinned MasakhaPOS splits, verifies their checksums, trains three CRFs and writes results to `results/`. Model files stay in `models/`. The notebook reads the saved results and includes a cell to rerun training.

## Method

The official train and test splits are used for each language. The development splits are downloaded and identified in the source manifest but are not used to select parameters. Each token is represented by its word, lowercase form, length, case and punctuation features, prefixes and suffixes of lengths one through three, and the same features for two neighboring words on each side. Sentence boundaries are explicit features.

The paper describes the feature families and use of sklearn-crfsuite. This implementation uses L-BFGS, L1 and L2 penalties of 0.1, up to 100 iterations and all possible transitions. The paper does not specify all these settings or provide the exact feature function in the linked repository. These choices can account for differences from the published results. Original token spelling is preserved for the main runs.

The Yoruba experiment also trains and tests with combining marks removed. A separate run applies the original model to stripped test tokens to measure the effect of changing only the input at evaluation time. Labels and sentence boundaries are unchanged.

Accuracy is the fraction of correctly tagged tokens. Per-tag precision, recall, F1 and support are saved in CSV files. Confusion matrices use gold tags on rows and predicted tags on columns.

## Measured results

| Experiment | Test accuracy | Published CRF | Difference |
|---|---:|---:|---:|
| Yoruba, original | 91.81% | 92.0% | −0.19 pp |
| Hausa, original | 89.93% | 89.8% | +0.13 pp |
| Yoruba, stripped train and test | 91.27% | — | −0.54 pp vs original |
| Yoruba, stripped test only | 72.11% | — | −19.70 pp vs original |

The original spelling runs are close to the published values. Removing marks from both training and test data reduced Yoruba accuracy by about half a percentage point. Removing them only at test time produced a much larger drop, consistent with a change in the input distribution. These results describe one implementation and the official test splits.

### Confusion matrices

![Yoruba original spelling confusion matrix](results/yor_original_confusion.png)

![Hausa original spelling confusion matrix](results/hau_original_confusion.png)

![Yoruba stripped training and test confusion matrix](results/yor_stripped_confusion.png)

![Yoruba stripped test only confusion matrix](results/yor_test_stripped_confusion.png)

The [summary](results/summary.json) records settings and accuracy. Per-tag and confusion CSVs are in `results/`.

## Data and limitations

The [MasakhaPOS repository](https://github.com/masakhane-io/masakhane-pos) specifies CC BY-NC 4.0 for the POS data. The underlying news sources have their own terms. The raw data is downloaded locally. The source is pinned to commit `376f4161f0425584d4bd7664122b56fa026926d3`.

The results are token weighted and can hide poor performance on rare tags. For example, the Hausa test set contains only three INTJ tokens and the model recalled none. Feature details and training settings may differ from the original experiment. Removing all combining marks also removes underdots, which can distinguish Yoruba letters.

## Reference

Dione et al. 2023. [MasakhaPOS: Part-of-Speech Tagging for Typologically Diverse African Languages](https://aclanthology.org/2023.acl-long.609/). ACL 2023.
