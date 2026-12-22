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

## Results

The official test set contains 16,281 records. Threshold optimization reduced the gap in false positive rates across sex groups from 7.23 to 0.10 percentage points. Overall accuracy fell by 1.82 points and the overall true positive rate fell by 6.71 points.

| Overall test metric | Baseline | Mitigated |
|---|---:|---:|
| Accuracy | 85.12% | 83.29% |
| Selection rate | 18.91% | 17.57% |
| False positive rate | 6.66% | 6.97% |
| True positive rate | 58.53% | 51.82% |

### Results by sex

The selection rate gap narrowed from 16.82 to 9.16 points. The true positive rate gap also narrowed, from 7.27 to 3.75 points. Equalized odds targets false and true positive rates across groups.

![Baseline and mitigated accuracy, selection rate and false positive rate by sex](results/sex_metrics.png)

### Results by race

Race was assessed separately. The selection rate gap narrowed from 14.11 to 11.40 points and the false positive rate gap narrowed from 6.54 to 5.34 points. The true positive rate gap widened from 9.51 to 12.41 points.

![Baseline and mitigated accuracy, selection rate and false positive rate by race](results/race_metrics.png)

These results come from one held-out split and one seeded set of randomized predictions. Some race groups have small test samples. The audit measures sex and race separately and does not establish fairness for a real decision system.

The [full report](results/report.md) explains the tradeoffs. The repository includes the [group metrics](results/group_metrics.csv), [overall metrics](results/overall_metrics.csv), [group gaps](results/gaps.csv), and [run metadata](results/run_metadata.json).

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
