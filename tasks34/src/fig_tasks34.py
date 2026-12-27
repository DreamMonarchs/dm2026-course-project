"""Draw the report figures for Task 3 and Task 4 as vector PDFs.

All panels read the数值 already produced by task3_weather.py / task4_thyroid.py
(plus the two supplementary baselines in weather_extra_predictions.npz), so the
figures and the tables in the report cannot drift apart.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

GRID = dict(alpha=0.25, linewidth=0.6, color="0.6")
ACCENT = "#26415E"
ACCENT2 = "#C1553F"


def style(ax, title=None, xlabel=None, ylabel=None):
    ax.grid(True, **GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if title:
        ax.set_title(title, fontsize=8.5)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)


def fig_task3_series(out: Path, weather_csv: Path) -> None:
    raw = pd.read_csv(weather_csv, parse_dates=["date"])
    df = raw.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    df["CO2 (ppm)"] = df["CO2 (ppm)"].replace(-9999, np.nan)

    fig, ax = plt.subplots(figsize=(7.0, 2.0))
    ax.plot(df["date"], df["CO2 (ppm)"], color=ACCENT, lw=0.35)
    split = df["date"].iloc[int(0.8 * len(df))]
    ax.axvspan(df["date"].min(), split, color="0.75", alpha=0.35, lw=0)
    ax.axvspan(split, df["date"].max(), color=ACCENT2, alpha=0.22, lw=0)
    ax.text(df["date"].min(), 522, " train (80%)", fontsize=7, color="0.35", va="top")
    ax.text(split, 522, " test (20%)", fontsize=7, color=ACCENT2, va="top")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    style(ax, None, "Time", "CO$_2$ (ppm)")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "task3_series.pdf")
    plt.close(fig)


def fig_task3_pred(out: Path, preds_csv: Path, extra_npz: Path) -> None:
    p = pd.read_csv(preds_csv, parse_dates=["target_date"])
    extra = np.load(extra_npz, allow_pickle=True)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35))
    ax = axes[0]
    ax.plot(p["target_date"], p["actual_co2"], color="0.15", lw=0.4, label="actual")
    ax.plot(p["target_date"], p["ridge_mlp_blend"], color=ACCENT2, lw=0.4, label="blend")
    ax.plot(p["target_date"], extra["lstm"], color=ACCENT, lw=0.35, ls="--", label="LSTM")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.legend(loc="upper left", fontsize=6.5, ncol=3, handlelength=1.4, columnspacing=0.8)
    style(ax, "(a) test period", "Time", "CO$_2$ (ppm)")

    ax = axes[1]
    tail = p["target_date"] >= p["target_date"].max() - pd.Timedelta(days=2)
    ax.plot(p["target_date"][tail], p["actual_co2"][tail], color="0.15", lw=0.7, label="actual")
    ax.plot(p["target_date"][tail], p["ridge_mlp_blend"][tail], color=ACCENT2, lw=0.7, label="blend")
    ax.plot(p["target_date"][tail], p["persistence"][tail], color="0.55", lw=0.6, ls=":", label="persistence")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %Hh"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=12))
    ax.tick_params(axis="x", labelrotation=0, labelsize=6)
    ax.legend(loc="lower right", fontsize=6.5, ncol=3, handlelength=1.4, columnspacing=0.8)
    style(ax, "(b) last two days", "Time", None)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "task3_pred.pdf")
    plt.close(fig)


def fig_task3_resid(out: Path, preds_csv: Path) -> None:
    p = pd.read_csv(preds_csv, parse_dates=["target_date"])
    r_blend = p["actual_co2"] - p["ridge_mlp_blend"]
    r_pers = p["actual_co2"] - p["persistence"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    ax = axes[0]
    ax.axhline(0, color="0.3", lw=0.6)
    ax.plot(p["target_date"], r_pers, color="0.6", lw=0.3, label="persistence")
    ax.plot(p["target_date"], r_blend, color=ACCENT2, lw=0.3, label="blend")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.legend(loc="upper left", fontsize=6.5, ncol=2, handlelength=1.4)
    style(ax, "(a) residual over time", "Time", "residual (ppm)")

    ax = axes[1]
    bins = np.linspace(-16, 16, 61)
    ax.hist(r_pers, bins=bins, color="0.68", alpha=0.85, label="persistence", density=True)
    ax.hist(r_blend, bins=bins, color=ACCENT2, alpha=0.55, label="blend", density=True)
    ax.axvline(0, color="0.3", lw=0.6)
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.4)
    style(ax, "(b) residual distribution", "residual (ppm)", "density")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "task3_resid.pdf")
    plt.close(fig)


def fig_task4_roc(out: Path, preds_csv: Path) -> None:
    from sklearn.metrics import auc, precision_recall_curve, roc_curve

    t = pd.read_csv(preds_csv)
    y, s = t["label"].to_numpy(), t["IF_GMM_score"].to_numpy()
    fpr, tpr, _ = roc_curve(y, s)
    pre, rec, _ = precision_recall_curve(y, s)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.6, ls=":")
    ax.plot(fpr, tpr, color=ACCENT, lw=1.1)
    ax.fill_between(fpr, tpr, color=ACCENT, alpha=0.12, lw=0)
    ax.text(0.35, 0.28, f"AUROC = {auc(fpr, tpr):.3f}", fontsize=7.5)
    style(ax, "(a) ROC", "false positive rate", "true positive rate")

    ax = axes[1]
    base = y.mean()
    ax.axhline(base, color="0.6", lw=0.6, ls=":", label=f"prevalence {base:.3f}")
    ax.plot(rec, pre, color=ACCENT2, lw=1.1, label=f"AP = {auc(rec, pre):.3f}")
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.4)
    style(ax, "(b) precision-recall", "recall", "precision")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "task4_roc.pdf")
    plt.close(fig)


def fig_task4_scores(out: Path, preds_csv: Path, tradeoff_csv: Path) -> None:
    t = pd.read_csv(preds_csv)
    normal = t.loc[t["label"] == 0, "IF_GMM_score"].to_numpy()
    abnormal = t.loc[t["label"] == 1, "IF_GMM_score"].to_numpy()
    tr = pd.read_csv(tradeoff_csv)
    tau = float(tr.loc[tr["quantile"] == 0.99, "threshold"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ax = axes[0]
    # 集成得分是“相对训练正常样本的经验累积概率”的平均，正常样本本身近似均匀，
    # 因此用分组箱线图 + 抽样散点来展示两类的分离程度，比直方图直观。
    rng = np.random.default_rng(0)
    sub = rng.choice(normal, size=min(400, len(normal)), replace=False)
    ax.boxplot([normal, abnormal], widths=0.45, showfliers=False,
               medianprops=dict(color="0.05", lw=1.0),
               boxprops=dict(color="0.3", lw=0.7),
               whiskerprops=dict(color="0.3", lw=0.7), capprops=dict(color="0.3", lw=0.7))
    ax.scatter(rng.normal(1.0, 0.06, len(sub)), sub, s=1.6, color="0.45", alpha=0.5, lw=0)
    ax.scatter(rng.normal(2.0, 0.06, len(abnormal)), abnormal, s=1.6, color=ACCENT2, alpha=0.6, lw=0)
    ax.axhline(tau, color="0.15", lw=0.9, ls="--")
    ax.text(0.62, tau + 0.012, r"$\tau$ = 99% quantile of training scores", fontsize=6.2)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"normal\n(n={len(normal)})", f"abnormal\n(n={len(abnormal)})"], fontsize=7)
    style(ax, "(a) ensemble score by class", None, "ensemble score")

    ax = axes[1]
    ax.plot(tr["quantile"], tr["precision"], marker="o", ms=2.6, lw=0.9, color=ACCENT, label="precision")
    ax.plot(tr["quantile"], tr["recall"], marker="s", ms=2.6, lw=0.9, color=ACCENT2, label="recall")
    ax.plot(tr["quantile"], tr["F1"], marker="^", ms=2.6, lw=0.9, color="0.25", label="F1")
    ax.axvline(0.99, color="0.4", lw=0.7, ls="--")
    ax.legend(loc="lower left", fontsize=6.5, handlelength=1.4)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    style(ax, "(b) threshold sweep", "training quantile used as threshold", "score")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "task4_scores.pdf")
    plt.close(fig)


def fig_task4_features(out: Path, stats_csv: Path, train_csv: Path) -> None:
    train = pd.read_csv(train_csv)
    stats = pd.read_csv(stats_csv)
    feats = [c for c in train.columns if c.startswith("feature_")]
    shift = (stats["test_abnormal_mean"] - stats["train_normal_mean"]) / stats["train_normal_std"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    ax = axes[0]
    ax.boxplot([train[f].to_numpy() for f in feats], widths=0.55, showfliers=False,
               medianprops=dict(color=ACCENT2, lw=0.8), boxprops=dict(color="0.35", lw=0.6),
               whiskerprops=dict(color="0.35", lw=0.6), capprops=dict(color="0.35", lw=0.6))
    ax.set_xticklabels([f.replace("feature_", "f") for f in feats], fontsize=7)
    ax.axhline(0, color="0.6", lw=0.5, ls=":")
    style(ax, "(a) training normals, 6 features", None, "raw value")

    ax = axes[1]
    order = np.argsort(-np.abs(shift.to_numpy()))
    ax.barh([feats[i].replace("feature_", "f") for i in order], shift.to_numpy()[order],
            color=[ACCENT2 if shift.iloc[i] < 0 else ACCENT for i in order], height=0.55)
    ax.axvline(0, color="0.4", lw=0.6)
    style(ax, "(b) abnormal shift (in training std)", "standardised mean difference", None)
    ax.invert_yaxis()
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "task4_features.pdf")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True, help="directory holding the json/csv outputs")
    ap.add_argument("--figures", required=True, help="where to write the pdf figures")
    ap.add_argument("--weather", required=True, help="raw weather.csv")
    args = ap.parse_args()

    out = Path(args.figures)
    out.mkdir(parents=True, exist_ok=True)
    o = Path(args.outputs)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6})

    fig_task3_series(out, Path(args.weather))
    fig_task3_pred(out, o / "weather_test_predictions.csv", o / "weather_extra_predictions.npz")
    fig_task3_resid(out, o / "weather_test_predictions.csv")
    fig_task4_roc(out, o / "thyroid_test_predictions.csv")
    fig_task4_scores(out, o / "thyroid_test_predictions.csv", o / "thyroid_threshold_tradeoff.csv")
    fig_task4_features(out, o / "thyroid_feature_stats.csv", o / ".." / "data" / "thyroid" / "train-set.csv")
    print("figures written to", out)


if __name__ == "__main__":
    main()
