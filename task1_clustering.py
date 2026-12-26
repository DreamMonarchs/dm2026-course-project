"""任务一：图像无监督聚类（Cluster 数据集，6 类 × 100 张）。

流程：统一缩放 -> 多组手工特征 -> 标准化/PCA -> K-Means -> 内部与外部指标评估。
运行：python task1_clustering.py
"""
import glob
import json
import os

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (adjusted_rand_score, confusion_matrix,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

from common import DATA, FIGDIR, RESULTS, SINGLE, purity, save_fig, save_json, setup_mpl
import matplotlib.pyplot as plt

setup_mpl()
IMG = 128


# ---------------------------------------------------------------- 特征
def load_images():
    root = os.path.join(DATA, "Cluster", "dataset")
    files = sorted(glob.glob(os.path.join(root, "*.png")))
    labels = json.load(open(os.path.join(DATA, "Cluster", "cluster_labels.json"),
                            encoding="utf-8"))
    names = [os.path.basename(f) for f in files]
    arr = np.zeros((len(files), IMG, IMG, 3), dtype=np.uint8)
    for i, f in enumerate(files):
        arr[i] = np.asarray(Image.open(f).convert("RGB").resize((IMG, IMG), Image.BILINEAR))
    y = np.array([labels[n] for n in names])
    return arr, y, names


def feat_color(img):
    """全局颜色直方图(3x16) + 2x2 分块颜色直方图(4x3x8)。"""
    out = []
    for c in range(3):
        h, _ = np.histogram(img[:, :, c], bins=16, range=(0, 256))
        out.append(h / (h.sum() + 1e-9))
    h2 = IMG // 2
    for i in range(2):
        for j in range(2):
            blk = img[i * h2:(i + 1) * h2, j * h2:(j + 1) * h2]
            for c in range(3):
                h, _ = np.histogram(blk[:, :, c], bins=8, range=(0, 256))
                out.append(h / (h.sum() + 1e-9))
    return np.concatenate(out)


def feat_hog(img, cell=16, bins=9):
    """方向梯度直方图：16x16 单元，9 个无符号方向，单元内 L2 归一化。"""
    gray = img.astype(np.float32).mean(axis=2) / 255.0
    gy, gx = np.gradient(gray)
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx) % np.pi
    idx = np.minimum((ang / np.pi * bins).astype(np.int32), bins - 1)
    n = IMG // cell
    cells = np.zeros((n, n, bins), dtype=np.float32)
    for yy in range(n):
        for xx in range(n):
            m = mag[yy * cell:(yy + 1) * cell, xx * cell:(xx + 1) * cell].ravel()
            b = idx[yy * cell:(yy + 1) * cell, xx * cell:(xx + 1) * cell].ravel()
            cells[yy, xx] = np.bincount(b, weights=m, minlength=bins)
    cells /= (np.linalg.norm(cells, axis=2, keepdims=True) + 1e-6)
    return cells.ravel()


def feat_raw(img, size=32):
    gray = Image.fromarray(img).convert("L").resize((size, size), Image.BILINEAR)
    return np.asarray(gray, dtype=np.float32).ravel() / 255.0


def feat_texture(img, n=4):
    """梯度幅值在 n x n 网格上的均值与标准差，描述纹理粗糙度。"""
    gray = img.astype(np.float32).mean(axis=2) / 255.0
    gy, gx = np.gradient(gray)
    mag = np.hypot(gx, gy)
    h = IMG // n
    out = []
    for i in range(n):
        for j in range(n):
            blk = mag[i * h:(i + 1) * h, j * h:(j + 1) * h]
            out += [blk.mean(), blk.std()]
    return np.array(out, dtype=np.float32)


def build_features(imgs):
    cache = os.path.join(RESULTS, "task1_features.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    print("  提取特征（600 张，首次较慢）...")
    feats = {
        "raw": np.stack([feat_raw(im) for im in imgs]),
        "color": np.stack([feat_color(im) for im in imgs]),
        "hog": np.stack([feat_hog(im) for im in imgs]),
        "texture": np.stack([feat_texture(im) for im in imgs]),
    }
    feats["color_hog"] = np.hstack([feats["color"], feats["hog"]])
    feats["all"] = np.hstack([feats["color"], feats["hog"], feats["texture"]])
    np.savez_compressed(cache, **feats)
    return feats


def small_feats(imgs, s, noise=0.0, seed=0):
    """降采样到 s×s 后的灰度像素 + 颜色直方图，可选注入高斯噪声。"""
    rng = np.random.default_rng(seed)
    out = []
    for im in imgs:
        a = np.asarray(Image.fromarray(im).resize((s, s), Image.BILINEAR), dtype=np.float32)
        if noise > 0:
            a = a + rng.normal(0.0, noise * 255.0, a.shape)
            a = np.clip(a, 0, 255)
        gray = a.mean(axis=2).ravel() / 255.0
        hist = np.concatenate([np.histogram(a[:, :, c], bins=16, range=(0, 256))[0] / (s * s)
                               for c in range(3)])
        out.append(np.hstack([gray, hist]))
    return np.stack(out)


def robustness(imgs, y):
    """分辨率与噪声两组鲁棒性实验：类别可分性很强时，用退化实验拉开差距。"""
    res, noi = {}, {}
    for s in [8, 16, 32, 64, 128]:
        X = small_feats(imgs, s)
        r = cluster_and_score(X, y)
        res[s] = {m: r[m] for m in ["silhouette", "nmi", "ari", "purity"]}
        res[s]["dim"] = int(X.shape[1])
        print("  res=%-4d dim=%-5d nmi=%.3f ari=%.3f sil=%.3f"
              % (s, X.shape[1], r["nmi"], r["ari"], r["silhouette"]))
    for sg in [0.0, 0.05, 0.10, 0.20, 0.40]:
        X = small_feats(imgs, 64, noise=sg, seed=1)
        r = cluster_and_score(X, y)
        noi[sg] = {m: r[m] for m in ["silhouette", "nmi", "ari", "purity"]}
        print("  noise=%-5.2f nmi=%.3f ari=%.3f sil=%.3f"
              % (sg, r["nmi"], r["ari"], r["silhouette"]))

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    ks = sorted(res)
    axes[0].plot(ks, [res[k]["silhouette"] for k in ks], "o-", color="black")
    axes[0].set_xlabel("Input resolution (pixels per side)")
    axes[0].set_ylabel("Silhouette")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(ks, [str(k) for k in ks])
    axes[0].grid(alpha=0.3)
    axes[0].set_title("(a) Resolution")

    ns = sorted(noi)
    axes[1].plot(ns, [noi[k]["silhouette"] for k in ns], "o-", color="black")
    axes[1].set_xlabel(r"Gaussian noise level $\sigma$")
    axes[1].set_ylabel("Silhouette")
    axes[1].grid(alpha=0.3)
    axes[1].set_title("(b) Noise at 64$\\times$64")
    for ax, ks2 in ((axes[0], ks), (axes[1], ns)):
        for k2, v in zip(ks2, ([res[k]["nmi"] for k in ks] if ax is axes[0]
                               else [noi[k]["nmi"] for k in ns])):
            if v < 0.999:
                ax.annotate("NMI\n%.3f" % v, (k2, res[k2]["silhouette"] if ax is axes[0]
                                              else noi[k2]["silhouette"]),
                            textcoords="offset points", xytext=(0, -14),
                            ha="center", fontsize=5.5)
    save_fig(fig, "task1_robust")
    return res, noi


# ---------------------------------------------------------------- 评估
def cluster_and_score(X, y, k=6):
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=min(50, Xs.shape[1], Xs.shape[0] - 1), random_state=0)
    Z = pca.fit_transform(Xs)
    km = KMeans(n_clusters=k, n_init=20, random_state=0)
    pred = km.fit_predict(Z)
    return {
        "silhouette": silhouette_score(Z, pred),
        "nmi": normalized_mutual_info_score(y, pred),
        "ari": adjusted_rand_score(y, pred),
        "purity": purity(y, pred),
        "pca_dim": Z.shape[1],
        "evr": float(pca.explained_variance_ratio_.sum()),
        "pred": pred,
        "Z": Z,
    }


def main():
    imgs, y, names = load_images()
    classes = sorted(set(y))
    print("  图像", imgs.shape, "类别", classes)
    feats = build_features(imgs)

    # ---- 1) 特征消融
    table = {}
    for key in ["raw", "color", "hog", "texture", "color_hog", "all"]:
        r = cluster_and_score(feats[key], y)
        table[key] = {m: r[m] for m in ["silhouette", "nmi", "ari", "purity"]}
        table[key]["dim"] = int(feats[key].shape[1])
        print("  %-10s dim=%-5d sil=%.3f nmi=%.3f ari=%.3f pur=%.3f"
              % (key, feats[key].shape[1], r["silhouette"], r["nmi"], r["ari"], r["purity"]))

    # ---- 2) 主方案：颜色 + HOG
    best_key = "color_hog"
    r = cluster_and_score(feats[best_key], y)
    pred, Z = r["pred"], r["Z"]

    # ---- 3) 肘部法
    Xs = StandardScaler().fit_transform(feats[best_key])
    Zall = PCA(n_components=50, random_state=0).fit_transform(Xs)
    sse = {}
    for k in range(1, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Zall)
        sse[k] = float(km.inertia_)

    # ---- 4) 轮廓系数随 k
    sil = {}
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Zall)
        sil[k] = float(silhouette_score(Zall, km.labels_))

    # ---- 图 1：t-SNE
    ts = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(Z)
    fig, ax = plt.subplots(figsize=SINGLE)
    for i, c in enumerate(range(6)):
        m = pred == c
        ax.scatter(ts[m, 0], ts[m, 1], s=4, alpha=0.85, label="C%d" % (c + 1), linewidths=0)
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.legend(markerscale=2.2, handletextpad=0.2, borderpad=0.2, ncol=2, loc="best")
    save_fig(fig, "task1_tsne")

    # ---- 图 2：肘部法 + 轮廓系数
    fig, ax1 = plt.subplots(figsize=SINGLE)
    ks = sorted(sse)
    ax1.plot(ks, [sse[k] / 1000 for k in ks], "o-", color="black", label="SSE")
    ax1.set_xlabel("Number of clusters $k$")
    ax1.set_ylabel(r"SSE ($\times 10^{3}$)")
    ax1.axvline(6, color="black", linestyle="--", linewidth=0.7)
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(sorted(sil), [sil[k] for k in sorted(sil)], "s--", color="0.45",
             label="Silhouette")
    ax2.set_ylabel("Silhouette", color="0.35")
    ax2.tick_params(axis="y", colors="0.35")
    save_fig(fig, "task1_elbow")

    # ---- 图 3：混淆矩阵（真类 vs 簇）
    cm = confusion_matrix([classes.index(v) for v in y], pred)
    fig, ax = plt.subplots(figsize=SINGLE)
    im = ax.imshow(cm, cmap="Greys")
    ax.set_xticks(range(6), ["C%d" % (i + 1) for i in range(6)])
    ax.set_yticks(range(6), [c.capitalize() for c in classes], rotation=0, fontsize=5.5)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("True class")
    for i in range(6):
        for j in range(6):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > cm.max() * 0.55 else "black")
    save_fig(fig, "task1_cm")

    # ---- 图 4：特征消融柱状图
    keys = ["raw", "color", "hog", "texture", "color_hog", "all"]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=SINGLE)
    ax.bar(x - 0.2, [table[k]["nmi"] for k in keys], width=0.38, color="0.25", label="NMI")
    ax.bar(x + 0.2, [table[k]["ari"] for k in keys], width=0.38, color="0.7", label="ARI")
    ax.set_xticks(x, ["raw", "color", "HOG", "texture", "C+H", "C+H+T"], fontsize=6.5)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(handletextpad=0.2, borderpad=0.2)
    save_fig(fig, "task1_ablation")

    # 各类簇分布
    cluster_sizes = np.bincount(pred, minlength=6)

    # ---- 5) 鲁棒性实验
    print("  鲁棒性实验 ...")
    res_tab, noi_tab = robustness(imgs, y)

    save_json("task1", {
        "n_images": int(len(y)),
        "classes": classes,
        "image_size": IMG,
        "feature_table": table,
        "main_feature": best_key,
        "main_result": {m: r[m] for m in ["silhouette", "nmi", "ari", "purity", "evr"]},
        "sse": sse,
        "silhouette_by_k": sil,
        "cluster_sizes": cluster_sizes,
        "confusion_matrix": cm,
        "cluster_class_map": [classes[int(np.argmax(cm[:, j]))] for j in range(6)],
        "robust_resolution": {str(k): v for k, v in res_tab.items()},
        "robust_noise": {str(k): v for k, v in noi_tab.items()},
    })
    print("  完成")


if __name__ == "__main__":
    main()
