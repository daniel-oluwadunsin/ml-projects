"""Run a reproducible group fairness audit on the UCI Adult dataset."""

import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame, count, false_positive_rate, selection_rate, true_positive_rate,
)
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from adult_data import SHA256, load_adult

SEED = 42
RESULTS_DIR = Path(__file__).resolve().parent / "results"
NUMERIC = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
METRICS = {
    "count": count,
    "accuracy": accuracy_score,
    "selection_rate": selection_rate,
    "false_positive_rate": false_positive_rate,
    "true_positive_rate": true_positive_rate,
}
RATE_METRICS = ["accuracy", "selection_rate", "false_positive_rate", "true_positive_rate"]


def make_model(columns: pd.Index) -> Pipeline:
    """Build preprocessing that is fitted only on the training subset."""
    categorical = [column for column in columns if column not in NUMERIC]
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric_steps, NUMERIC),
        ("categorical", categorical_steps, categorical),
    ])
    return Pipeline([
        ("preprocess", preprocessing),
        ("classifier", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])


def measure(y: pd.Series, predictions: np.ndarray, sensitive: pd.DataFrame, model: str):
    """Use Fairlearn to calculate overall and separate group metrics."""
    overall = None
    groups, gaps = [], []
    for attribute in ("sex", "race"):
        frame = MetricFrame(
            metrics=METRICS, y_true=y, y_pred=predictions,
            sensitive_features=sensitive[attribute],
        )
        if overall is None:
            overall = {"model": model, **{key: float(value) for key, value in frame.overall.items()}}
        for group, row in frame.by_group.iterrows():
            groups.append({
                "model": model, "attribute": attribute, "group": group,
                **{key: float(value) for key, value in row.items()},
            })
        differences = frame.difference()
        gaps.append({
            "model": model, "attribute": attribute,
            **{key: float(differences[key]) for key in RATE_METRICS},
        })
    return overall, groups, gaps


def plot_groups(groups: pd.DataFrame, attribute: str, output: Path) -> None:
    """Plot the three requested metrics before and after mitigation."""
    subset = groups[groups["attribute"] == attribute]
    labels = sorted(subset["group"].unique())
    positions = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, metric in zip(axes, RATE_METRICS[:3], strict=True):
        series = ((-0.2, "baseline", "#4477aa"), (0.2, "mitigated", "#cc6677"))
        for offset, model, color in series:
            values = subset[subset["model"] == model].set_index("group").loc[labels, metric]
            ax.bar(positions + offset, values, width=0.4, label=model.title(), color=color)
        ax.set_title(metric.replace("_", " ").title())
        ax.set_xticks(positions, labels, rotation=25, ha="right")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Rate")
    axes[-1].legend(loc="upper right")
    fig.suptitle(f"Adult test set by {attribute}")
    fig.tight_layout()
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_audit(output_dir: Path = RESULTS_DIR):
    """Fit on training data, calibrate on a holdout, and audit the official test set."""
    train, test = load_adult()
    fit, calibration = train_test_split(
        train, test_size=0.25, stratify=train["income"], random_state=SEED
    )
    excluded = ["income", "sex", "race"]
    x_fit, y_fit = fit.drop(columns=excluded), fit["income"]
    x_cal = calibration.drop(columns=excluded)
    x_test, y_test = test.drop(columns=excluded), test["income"].reset_index(drop=True)
    sensitive = test[["sex", "race"]].reset_index(drop=True)

    baseline = make_model(x_fit.columns)
    baseline.fit(x_fit, y_fit)
    # Fit thresholds on the calibration subset; the official test set stays held out.
    mitigator = ThresholdOptimizer(
        estimator=baseline, constraints="equalized_odds", objective="accuracy_score",
        predict_method="predict_proba", prefit=True, grid_size=200,
    )
    mitigator.fit(x_cal, calibration["income"], sensitive_features=calibration["sex"])
    predictions = {
        "baseline": baseline.predict(x_test),
        "mitigated": mitigator.predict(
            x_test, sensitive_features=sensitive["sex"], random_state=SEED
        ),
    }

    overall_rows, group_rows, gap_rows = [], [], []
    for name, prediction in predictions.items():
        overall, groups, gaps = measure(y_test, prediction, sensitive, name)
        overall_rows.append(overall)
        group_rows.extend(groups)
        gap_rows.extend(gaps)
    overall = pd.DataFrame(overall_rows)
    groups = pd.DataFrame(group_rows)
    gaps = pd.DataFrame(gap_rows)
    overall["count"] = overall["count"].astype(int)
    groups["count"] = groups["count"].astype(int)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in (("overall_metrics", overall), ("group_metrics", groups), ("gaps", gaps)):
        table.to_csv(output_dir / f"{name}.csv", index=False, float_format="%.6f")
    for attribute in ("sex", "race"):
        plot_groups(groups, attribute, output_dir / f"{attribute}_metrics.png")
    metadata = {
        "dataset": "UCI Adult", "archive_sha256": SHA256, "seed": SEED,
        "fit_rows": len(fit), "calibration_rows": len(calibration), "test_rows": len(test),
        "mitigation": "ThresholdOptimizer", "constraint": "equalized_odds",
        "sensitive_attribute_for_mitigation": "sex", "grid_size": 200,
        "excluded_model_features": excluded, "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("numpy", "pandas", "scikit-learn", "fairlearn", "matplotlib")
        },
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return overall, groups, gaps


if __name__ == "__main__":
    overall, _, gaps = run_audit()
    print("Overall test metrics:\n", overall.to_string(index=False))
    print("\nGroup gaps (maximum minus minimum):\n", gaps.to_string(index=False))
    print(f"\nResults saved to {RESULTS_DIR}")
