# AI Fairness Audit

A small, reproducible audit of a logistic regression model on the UCI Adult Income dataset. It compares accuracy, selection rates and false positive rates across recorded sex and race groups, then evaluates Fairlearn threshold optimization.

## Setup

Use Python 3.12. From this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python audit.py
```

The first run downloads the official UCI archive and verifies its checksum. The archive is cached in `data/` and excluded from Git. The script writes CSV tables, charts and run metadata to `results/`. The pinned environment was run on macOS with Python 3.12.14.

For the notebook:

```bash
jupyter notebook AI_Fairness_Audit.ipynb
```

Run all cells to reproduce the audit. The notebook calls the same code as the command line script. An executed copy is included.

## Method

The original UCI train/test split is preserved. The training file is split into fitting and calibration subsets using seed 42. A preprocessing pipeline and logistic regression are fitted on the fitting subset. Fairlearn's `ThresholdOptimizer` uses the calibration subset to target equalized odds across sex groups. The official test set is used for the final comparison. The postprocessor needs sex at prediction time; race is assessed separately.

Fairlearn `MetricFrame` computes group accuracy, selection rate, false positive rate and true positive rate. Selection rate is the fraction predicted above $50,000; false positive rate is the fraction of actual negatives predicted positive. Reported gaps are the largest minus smallest group rate. See the [experiment report](results/report.md) for measured findings and limitations.

## Files

- `adult_data.py`: verified UCI download and data loading.
- `audit.py`: model fitting, mitigation, metrics and charts.
- `AI_Fairness_Audit.ipynb`: interactive walkthrough.
- `results/`: measured tables, charts, metadata and report.
- `requirements.in` and `requirements.txt`: direct dependencies and pinned environment.

## Sources

- Weerts et al. (2023), [Fairlearn: Assessing and Improving Fairness of AI Systems](https://jmlr.org/papers/v24/23-0389.html), *JMLR* 24(257).
- Becker and Kohavi (1996), [Adult dataset](https://doi.org/10.24432/C5XW20), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Fairlearn](https://github.com/fairlearn/fairlearn) and its [ThresholdOptimizer documentation](https://fairlearn.org/stable/api_reference/generated/fairlearn.postprocessing.ThresholdOptimizer.html).
