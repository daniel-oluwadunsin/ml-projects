# AI Fairness Audit: experiment report

## Setup

The logistic regression predicts whether recorded income exceeds $50,000. We used 24,420 rows for fitting, 8,141 for threshold calibration and the official 16,281-row UCI test split for evaluation. The training split was stratified by income with seed 42. Preprocessing was fitted on the fitting subset only. Sex and race were excluded from the logistic regression inputs.

Fairlearn's `ThresholdOptimizer` fitted group-specific thresholds on the calibration subset, targeting equalized odds across the dataset's sex groups while optimizing accuracy. It requires sex at prediction time and can randomize decisions; the test predictions used seed 42. Race was audited separately and was not a constraint. All rates below are from the held-out test split.

## Results

| Overall metric | Baseline | Mitigated |
|---|---:|---:|
| Accuracy | 85.12% | 83.29% |
| Selection rate | 18.91% | 17.57% |
| False positive rate | 6.66% | 6.97% |
| True positive rate | 58.53% | 51.82% |

Each gap is the maximum minus minimum rate across the recorded groups, in percentage points.

| Attribute | Metric | Baseline gap | Mitigated gap |
|---|---|---:|---:|
| Sex | Accuracy | 11.55 | 7.43 |
| Sex | Selection rate | 16.82 | 9.16 |
| Sex | False positive rate | 7.23 | 0.10 |
| Sex | True positive rate | 7.27 | 3.75 |
| Race | Accuracy | 8.70 | 9.73 |
| Race | Selection rate | 14.11 | 11.40 |
| Race | False positive rate | 6.54 | 5.34 |
| Race | True positive rate | 9.51 | 12.41 |

The sex false positive rate gap narrowed from 7.23 to 0.10 points, and the true positive rate gap also narrowed. Overall accuracy fell by 1.82 points and the overall true positive rate fell by 6.71 points. The race true positive rate gap widened, even though the race selection rate and false positive rate gaps narrowed. These are observed results for one split and one seeded realization of the randomized predictions.

See [group metrics](group_metrics.csv), [overall metrics](overall_metrics.csv), [gaps](gaps.csv), and [run metadata](run_metadata.json). Charts: [sex](sex_metrics.png) and [race](race_metrics.png).

## Limitations

The Adult dataset reflects historical US census data and its recorded categories do not represent all identities. Some race groups have small test samples (135 and 159 rows for the two smallest), so rates and gaps can be unstable. This audit reports sex and race separately and does not assess their intersections. Excluding these columns from the baseline does not remove information carried by other features.

Equalized odds concerns false and true positive rates; it does not establish that income labels, the task, or a deployment is fair. Group-specific thresholds require sensitive attributes at prediction time and raise practical and ethical questions. Evaluate the intended use, harms, uncertainty and affected populations before considering any real decision system.
