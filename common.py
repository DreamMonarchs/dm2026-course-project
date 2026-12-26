"""公共工具：路径、指标、绘图风格。所有图内文字用英文（课程模板要求）。"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
FIGDIR = os.path.join(RESULTS, "figures")

for d in (RESULTS, FIGDIR):
    os.makedirs(d, exist_ok=True)

# 单栏约 3.35 in，双栏约 7.0 in；字号 8 pt 对应模板“图内文字六号(7.5pt)”
SINGLE = (3.35, 2.35)
DOUBLE = (7.0, 2.3)


def setup_mpl():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "grid.linewidth": 0.4,
        "lines.linewidth": 0.9,
        "lines.markersize": 2.5,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def save_fig(fig, name):
    """同时存 PDF（给 LaTeX 用）和 PNG（方便直接查看）。"""
    pdf = os.path.join(FIGDIR, name + ".pdf")
    png = os.path.join(FIGDIR, name + ".png")
    fig.savefig(pdf)
    fig.savefig(png)
    plt.close(fig)
    print("  figure ->", png)


def save_json(name, obj):
    p = os.path.join(RESULTS, name + ".json")

    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(str(type(o)))

    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=conv)
    print("  json   ->", p)


def purity(y_true, y_pred):
    """按每个簇的多数类计算纯度。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    total = 0
    for c in np.unique(y_pred):
        idx = y_pred == c
        if idx.sum() == 0:
            continue
        vals, cnts = np.unique(y_true[idx], return_counts=True)
        total += cnts.max()
    return total / len(y_true)
