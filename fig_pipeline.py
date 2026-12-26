"""绘制任务二的方法流程图（用 matplotlib 画，输出 pdf/png，供报告 figure* 使用）。

运行：python fig_pipeline.py
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import save_fig, setup_mpl

setup_mpl()
FS = 6.2


def box(ax, x, y, w, h, text, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.02",
                                linewidth=0.7, edgecolor="black", facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FS, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=6,
                                 linewidth=0.7, color="black", shrinkA=0, shrinkB=0))


def chain(ax, y, h, items, x0=0.015, gap=0.026, total=0.97):
    n = len(items)
    w = (total - gap * (n - 1)) / n
    for i, t in enumerate(items):
        x = x0 + i * (w + gap)
        box(ax, x, y, w, h, t, fc="white" if i % 2 == 0 else "0.93")
        if i:
            arrow(ax, x - gap, y + h / 2, x, y + h / 2)
    return w


fig, ax = plt.subplots(figsize=(7.0, 3.05))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

ax.text(0.012, 0.955, "(a) Supervised main line", fontsize=FS + 0.6, ha="left", va="center")
chain(ax, 0.60, 0.25, [
    "Image\n$256\\times256$",
    "ResNet18 GAP\n512-d",
    "Colour hist\n96-d",
    "Standard-\nscaler",
    "5-fold CV\nLR / SVM / RF",
    "Best model\n+ OOF thr. $\\tau$",
    "Test\nAUROC, F1",
])

ax.text(0.012, 0.485, "(b) Unsupervised control (normal samples only)", fontsize=FS + 0.6,
        ha="left", va="center")
chain(ax, 0.14, 0.25, [
    "200 normal\n$224\\times224$",
    "ResNet18 layer2\n784 x 128-d",
    "40k patches\n$\\to$ k-means",
    "Memory bank\n3000 cores",
    "Max patch\ndistance = $s(x)$",
    "AUROC",
])

ax.text(0.5, 0.045, "Test set: 55 / 47 images (15 anomalous each), image-level evaluation",
        fontsize=FS, ha="center", va="center", style="italic")

save_fig(fig, "task2_pipeline")
