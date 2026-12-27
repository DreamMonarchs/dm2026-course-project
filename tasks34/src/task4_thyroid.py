"""Task 4: unsupervised thyroid disease screening from normal samples only.

The training set contains only label-0 (normal) samples.  Test labels are used
*only* for final evaluation; model fitting, score normalization, and thresholds
use the training normals alone.

Final detector
--------------
An equal-weight rank ensemble of:
* Isolation Forest: non-parametric, captures global isolation.
* 2-component Gaussian mixture: captures multivariate normal density.

For every detector, the anomaly threshold is the 99th percentile of its scores
on the training normals.  This is a high-specificity operating point suitable
for a screening task.

Example
-------
python src/task4_thyroid.py --thyroid-dir data/thyroid --out outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from common import ROOT, configure_matplotlib, ensure_dir, save_json


QUANTILE = 0.99


def evaluate_scores(
    y_true: np.ndarray,
    train_scores: np.ndarray,
    test_scores: np.ndarray,
    quantile: float = QUANTILE,
) -> tuple[dict, np.ndarray, float]:
    """Evaluate one score vector at an unsupervised threshold."""
    threshold = float(np.quantile(train_scores, quantile))
    predicted = (test_scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    metrics = {
        "AUROC": float(roc_auc_score(y_true, test_scores)),
        "AP": float(average_precision_score(y_true, test_scores)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "F1": float(f1_score(y_true, predicted, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "predicted_positive": int(predicted.sum()),
        "threshold": threshold,
    }
    return metrics, predicted, threshold


def empirical_cdf(train_scores: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Map scores to their empirical CDF w.r.t. the training normal scores."""
    sorted_train = np.sort(train_scores)
    return (np.searchsorted(sorted_train, scores, side="right") + 1.0) / (
        len(sorted_train) + 1.0
    )


def fit_detectors(X: np.ndarray, X_test: np.ndarray) -> tuple[dict, dict]:
    """Fit all comparison detectors on training normals; return scores and models."""
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    Xts = scaler.transform(X_test)
    scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # Robust global Mahalanobis distance.
    mcd = MinCovDet(random_state=42, support_fraction=0.8).fit(Xs)
    inv_cov = np.linalg.pinv(mcd.covariance_)
    mean = mcd.location_

    def mahalanobis(Z: np.ndarray) -> np.ndarray:
        centered = Z - mean
        return np.sum(centered @ inv_cov * centered, axis=1)

    scores["Mahalanobis"] = (mahalanobis(Xs), mahalanobis(Xts))

    # k-nearest-neighbour distance, excluding the query point itself.
    k = 40
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=1).fit(Xs)
    train_dist = nn.kneighbors(Xs)[0][:, 1:].mean(axis=1)
    test_dist = NearestNeighbors(n_neighbors=k, n_jobs=1).fit(Xs).kneighbors(Xts)[0].mean(axis=1)
    scores["kNN_40"] = (train_dist, test_dist)

    # Local Outlier Factor in novelty mode.
    lof = LocalOutlierFactor(n_neighbors=40, novelty=True, contamination=0.01, n_jobs=1).fit(Xs)
    scores["LOF_40"] = (-lof.decision_function(Xs), -lof.decision_function(Xts))

    # One-class SVM.
    ocsvm = OneClassSVM(kernel="rbf", nu=0.01, gamma="scale").fit(Xs)
    scores["OneClassSVM"] = (-ocsvm.decision_function(Xs), -ocsvm.decision_function(Xts))

    # Two-component Gaussian mixture density.
    gmm = GaussianMixture(
        n_components=2,
        covariance_type="full",
        random_state=42,
        reg_covar=1e-6,
        max_iter=500,
    ).fit(Xs)
    scores["GMM_2"] = (-gmm.score_samples(Xs), -gmm.score_samples(Xts))

    # Isolation Forest: higher score = more isolated.
    isolation = IsolationForest(
        n_estimators=300,
        contamination=0.01,
        max_features=1.0,
        random_state=42,
        n_jobs=1,
    ).fit(Xs)
    scores["IsolationForest"] = (-isolation.score_samples(Xs), -isolation.score_samples(Xts))

    # PCA reconstruction error, a linear generative baseline.
    pca = PCA(n_components=2, random_state=42).fit(Xs)
    train_recon = np.sum((Xs - pca.inverse_transform(pca.transform(Xs))) ** 2, axis=1)
    test_recon = np.sum((Xts - pca.inverse_transform(pca.transform(Xts))) ** 2, axis=1)
    scores["PCA_2"] = (train_recon, test_recon)

    # Rank ensemble of Isolation Forest and GMM.  Rank normalisation makes the
    # two very different score scales comparable.
    scores["IF_GMM_ensemble"] = (
        np.mean(
            [
                empirical_cdf(scores["IsolationForest"][0], scores["IsolationForest"][0]),
                empirical_cdf(scores["GMM_2"][0], scores["GMM_2"][0]),
            ],
            axis=0,
        ),
        np.mean(
            [
                empirical_cdf(scores["IsolationForest"][0], scores["IsolationForest"][1]),
                empirical_cdf(scores["GMM_2"][0], scores["GMM_2"][1]),
            ],
            axis=0,
        ),
    )

    models = {
        "scaler": scaler,
        "mcd": mcd,
        "gmm": gmm,
        "isolation_forest": isolation,
        "pca": pca,
        "gmm_bic": None,
    }
    return scores, models


def make_figures(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scores: dict[str, tuple[np.ndarray, np.ndarray]],
    all_metrics: dict[str, dict],
    figure_dir: Path,
) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    # PCA scatter: use only training normals to fit the projection.
    scaler = StandardScaler().fit(X_train)
    pca = PCA(n_components=2, random_state=42).fit(scaler.transform(X_train))
    train_2d = pca.transform(scaler.transform(X_train))
    test_2d = pca.transform(scaler.transform(X_test))
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.scatter(train_2d[:, 0], train_2d[:, 1], s=8, alpha=0.25, color="#4C78A8", label="Train normal")
    ax.scatter(
        test_2d[y_test == 0, 0],
        test_2d[y_test == 0, 1],
        s=8,
        alpha=0.25,
        color="#72B7B2",
        label="Test normal",
    )
    ax.scatter(
        test_2d[y_test == 1, 0],
        test_2d[y_test == 1, 1],
        s=22,
        alpha=0.85,
        color="#E45756",
        edgecolor="white",
        linewidth=0.3,
        label="Test abnormal",
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("PCA projection of the thyroid data")
    ax.legend(loc="upper right")
    fig.savefig(figure_dir / "fig_task4_pca.png")
    plt.close(fig)

    # ROC and precision-recall curves for the three strongest detectors.
    names = ["IsolationForest", "GMM_2", "IF_GMM_ensemble"]
    labels = {
        "IsolationForest": "IsolationForest",
        "GMM_2": "GMM (2 components)",
        "IF_GMM_ensemble": "IF+GMM ensemble",
    }
    colors = {
        "IsolationForest": "#54A24B",
        "GMM_2": "#F58518",
        "IF_GMM_ensemble": "#B279A2",
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.0))
    ax = axes[0]
    from sklearn.metrics import precision_recall_curve, roc_curve

    for name in names:
        fpr, tpr, _ = roc_curve(y_test, scores[name][1])
        ax.plot(fpr, tpr, lw=1.6, color=colors[name])
    ax.plot([0, 1], [0, 1], color="#888888", ls="--", lw=1.0)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC")

    ax = axes[1]
    for name in names:
        precision, recall, _ = precision_recall_curve(y_test, scores[name][1])
        ax.plot(recall, precision, lw=1.6, color=colors[name])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall")
    handles = [plt.Line2D([], [], color=colors[name], lw=1.6) for name in names]
    fig.legend(
        handles,
        [labels[name] for name in names],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.subplots_adjust(bottom=0.27, top=0.88, left=0.08, right=0.98, wspace=0.25)
    fig.savefig(figure_dir / "fig_task4_roc_pr.png")
    plt.close(fig)

    # Empirical CDF of the final compound score: this is more informative than
    # a histogram because the rank scores of abnormal points pile up near 1.
    train_scores, test_scores = scores["IF_GMM_ensemble"]
    threshold = all_metrics["IF_GMM_ensemble"]["threshold"]
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    for values, label, color in [
        (train_scores, "Train normal", "#4C78A8"),
        (test_scores[y_test == 0], "Test normal", "#72B7B2"),
        (test_scores[y_test == 1], "Test abnormal", "#E45756"),
    ]:
        ordered = np.sort(values)
        ax.step(ordered, np.arange(1, len(ordered) + 1) / len(ordered), where="post", lw=1.5, color=color, label=label)
    ax.axvline(threshold, color="#222222", ls="--", lw=1.2, label=f"Threshold ({threshold:.3f})")
    ax.set_xlabel("Rank-ensemble anomaly score")
    ax.set_ylabel("Empirical cumulative fraction")
    ax.set_title("Empirical CDF of the final detector scores")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)
    fig.savefig(figure_dir / "fig_task4_score_distribution.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thyroid-dir", default=str(ROOT / "data" / "thyroid"))
    parser.add_argument("--out", default=str(ROOT / "outputs"))
    args = parser.parse_args()

    out = ensure_dir(args.out)
    figure_dir = ensure_dir(out / "figures")

    train_path = Path(args.thyroid_dir) / "train-set.csv"
    test_path = Path(args.thyroid_dir) / "test-set.csv"
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    y_test = test["label"].astype(int).to_numpy()
    X_test = test.drop(columns="label").to_numpy(dtype=float)
    X_train = train.to_numpy(dtype=float)

    scores, models = fit_detectors(X_train, X_test)

    all_metrics = {}
    predicted = {}
    for name, (train_scores, test_scores) in scores.items():
        metrics, labels, threshold = evaluate_scores(y_test, train_scores, test_scores)
        all_metrics[name] = metrics
        predicted[name] = labels
    comparison = pd.DataFrame(all_metrics).T
    comparison.to_csv(out / "thyroid_method_comparison.csv")
    pd.DataFrame(
        {
            "label": y_test,
            "IF_GMM_score": scores["IF_GMM_ensemble"][1],
            "IF_GMM_prediction": predicted["IF_GMM_ensemble"],
        }
    ).to_csv(out / "thyroid_test_predictions.csv", index=False)

    # Threshold operating-point study for the final ensemble.
    threshold_rows = []
    for q in (0.90, 0.95, 0.975, 0.99, 0.992, 0.995, 0.998):
        metrics, _, _ = evaluate_scores(y_test, scores["IF_GMM_ensemble"][0], scores["IF_GMM_ensemble"][1], q)
        threshold_rows.append(
            {
                "quantile": q,
                "threshold": metrics["threshold"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "F1": metrics["F1"],
                "TP": metrics["TP"],
                "FP": metrics["FP"],
                "predicted_positive": metrics["predicted_positive"],
            }
        )
    threshold_table = pd.DataFrame(threshold_rows)
    threshold_table.to_csv(out / "thyroid_threshold_tradeoff.csv", index=False)

    # Feature statistics by label (for interpretation only; not used for fitting).
    stats = []
    feature_names = [c for c in test.columns if c != "label"]
    for column in feature_names:
        row = {"feature": column}
        for group, label in [("train_normal", None), ("test_normal", 0), ("test_abnormal", 1)]:
            values = X_train[:, feature_names.index(column)] if label is None else X_test[y_test == label, feature_names.index(column)]
            row[f"{group}_mean"] = float(np.mean(values))
            row[f"{group}_std"] = float(np.std(values))
        stats.append(row)
    pd.DataFrame(stats).to_csv(out / "thyroid_feature_stats.csv", index=False)

    final = all_metrics["IF_GMM_ensemble"]
    summary = {
        "task": "Task 4 - unsupervised disease screening",
        "dataset": {
            "train_rows": int(len(train)),
            "train_features": int(X_train.shape[1]),
            "test_rows": int(len(test)),
            "test_abnormal": int(y_test.sum()),
            "test_normal": int((y_test == 0).sum()),
            "test_abnormal_rate": float(y_test.mean()),
            "column_names": feature_names,
        },
        "protocol": {
            "training_labels": "none (all training rows are normal)",
            "labels_usage": "test labels used only for final evaluation",
            "threshold": "99th percentile of the training-normal score distribution",
            "scaler_fit": "training normals only",
        },
        "methods": all_metrics,
        "final_model": {
            "name": "IsolationForest + 2-component GMM rank ensemble",
            "component_weights": "equal",
            "isolation_forest": {"n_estimators": 300, "contamination": 0.01, "random_state": 42},
            "gmm": {"n_components": 2, "covariance_type": "full", "random_state": 42},
            "threshold_quantile": QUANTILE,
        },
        "threshold_tradeoff": threshold_rows,
    }
    save_json(summary, out / "thyroid_results.json")
    make_figures(X_train, X_test, y_test, scores, all_metrics, figure_dir)

    # AUC/AP values are the primary comparison because they are threshold-free.
    print(comparison[["AUROC", "AP", "F1", "precision", "recall", "accuracy", "balanced_accuracy"]].round(4).to_string())
    print("\nFinal model confusion counts:", {k: final[k] for k in ("TP", "FP", "FN", "TN")})
    print(f"Saved figures to {figure_dir}")


if __name__ == "__main__":
    main()
