"""任务二：图像异常检测（Image_Anomaly_Detection：hazelnut / zipper）。

设定：训练集提供 200 张正常 + 50 张异常（缺陷）图像，因此采用“有监督分类 + 无监督对照”的设计。

主线方法
  ResNet18(ImageNet 预训练) 全局平均池化特征(512) + 颜色直方图(96) -> 标准化
  -> 逻辑回归 / RBF-SVM / 随机森林，5 折交叉验证选模型，OOF 预测确定阈值 -> 测试集评估。

对照方法（只用 200 张正常样本的无监督设定）
  PatchCore-lite：ResNet18 中层 patch 特征 + 记忆库最近邻距离；
  单类 SVM、孤立森林（全局特征）。

运行：python task2_anomaly.py
"""
import glob
import json
import os
import warnings

import numpy as np
import torch
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM, SVC
from torchvision.models import ResNet18_Weights, resnet18

from common import DATA, SINGLE, save_fig, save_json, setup_mpl
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
setup_mpl()
torch.set_num_threads(max(1, os.cpu_count() - 1))

ROOT = os.path.join(DATA, "Image_Anomaly_Detection")
SIZE = 256
PATCH_SIZE = 224
BANK = 3000
CATS = ["hazelnut", "zipper"]

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------------------------------------------------------- 数据
def load_split(cat):
    def read(paths, size):
        return [np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR),
                           dtype=np.uint8) for p in paths]

    good = sorted(glob.glob(os.path.join(ROOT, cat, "train", "good", "*")))
    bad = sorted(glob.glob(os.path.join(ROOT, cat, "train", "bad", "*")))
    test = sorted(glob.glob(os.path.join(ROOT, cat, "test", "*")))
    labels = json.load(open(os.path.join(ROOT, "image_anomaly_labels.json"), encoding="utf-8"))
    y_test = np.array([1 if labels[os.path.relpath(p, ROOT).replace("\\", "/")]["label"] == "bad"
                       else 0 for p in test])
    return read(good, SIZE), read(bad, SIZE), read(test, SIZE), y_test, \
        read(good, PATCH_SIZE), read(bad, PATCH_SIZE), read(test, PATCH_SIZE)


# ---------------------------------------------------------------- 特征
class Nets:
    def __init__(self):
        self.gap = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
        self.gap.fc = torch.nn.Identity()
        self.patch = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
        self.out = {}
        self.patch.layer2.register_forward_hook(lambda m, i, o: self.out.__setitem__("l2", o))
        self.pool = torch.nn.AvgPool2d(3, stride=1, padding=1)

    @torch.no_grad()
    def global_feat(self, imgs, bs=8):
        res = []
        for i in range(0, len(imgs), bs):
            x = torch.from_numpy(np.stack(imgs[i:i + bs]).astype(np.float32) / 255.0)
            x = (x.permute(0, 3, 1, 2) - MEAN) / STD
            res.append(self.gap(x).numpy())
        return np.concatenate(res).astype(np.float32)

    @torch.no_grad()
    def patch_feat(self, imgs, bs=4):
        res = []
        for i in range(0, len(imgs), bs):
            x = torch.from_numpy(np.stack(imgs[i:i + bs]).astype(np.float32) / 255.0)
            x = (x.permute(0, 3, 1, 2) - MEAN) / STD
            self.patch(x)
            f = self.pool(self.out["l2"])
            f = f / (f.norm(dim=1, keepdim=True) + 1e-8)
            f = f.flatten(2).permute(0, 2, 1)
            f = f / (f.norm(dim=2, keepdim=True) + 1e-8)
            for b in range(len(f)):
                res.append(f[b].numpy().astype(np.float32))
        return res


def color_hist(imgs, bins=32):
    out = []
    for a in imgs:
        f = []
        for c in range(3):
            h, _ = np.histogram(a[:, :, c], bins=bins, range=(0, 256))
            f.append(h / h.sum())
        out.append(np.concatenate(f))
    return np.array(out, dtype=np.float32)


def patch_scores(feats, bank, agg="max"):
    out = []
    for p in feats:
        d = 1.0 - (p @ bank.T).max(axis=1)
        out.append(float(d.max() if agg == "max" else np.sort(d)[-max(1, len(d) // 200):].mean()))
    return np.array(out)


# ---------------------------------------------------------------- 监督模型
def make_models():
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")),
        "RBF-SVM": make_pipeline(
            StandardScaler(), SVC(C=1.0, gamma="scale", class_weight="balanced")),
        "RandomForest": RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                               random_state=0),
    }


def decision(m, X):
    return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)


def best_f1_threshold(y, s):
    cand = np.unique(np.round(s, 6))
    best = (-1.0, 0.0)
    for th in cand:
        f1 = f1_score(y, (s > th).astype(int), zero_division=0)
        if f1 > best[0]:
            best = (f1, float(th))
    return best[1]


def run_category(cat, nets):
    good, bad, test, y_test, g_p, b_p, t_p = load_split(cat)
    print("  %s: train good=%d bad=%d, test=%d (pos=%d)"
          % (cat, len(good), len(bad), len(test), int(y_test.sum())))

    # ---- 特征
    Fg = np.hstack([nets.global_feat(good), color_hist(good)])
    Fb = np.hstack([nets.global_feat(bad), color_hist(bad)])
    Ft = np.hstack([nets.global_feat(test), color_hist(test)])
    X = np.vstack([Fg, Fb])
    y = np.r_[np.zeros(len(Fg)), np.ones(len(Fb))]

    # ---- 5 折交叉验证 + OOF 阈值
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    models = make_models()
    cv_auc, oof = {}, {}
    for name, m in models.items():
        o = np.zeros(len(y))
        for tr, te in cv.split(X, y):
            m.fit(X[tr], y[tr])
            o[te] = decision(m, X[te])
        oof[name] = o
        cv_auc[name] = roc_auc_score(y, o)
        print("    %-18s CV AUC=%.4f" % (name, cv_auc[name]))

    best_name = max(cv_auc, key=cv_auc.get)
    th = best_f1_threshold(y, oof[best_name])
    clf = models[best_name].fit(X, y)
    s_test = decision(clf, Ft)
    pred = (s_test > th).astype(int)

    auroc = roc_auc_score(y_test, s_test)
    metrics = {
        "threshold": float(th),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_test, pred)),
    }
    print("    选中 %s, th=%.4f, TEST AUC=%.4f, P=%.3f R=%.3f F1=%.3f Acc=%.3f"
          % (best_name, th, auroc, metrics["precision"], metrics["recall"],
             metrics["f1"], metrics["accuracy"]))

    # ---- 特征消融（用选中模型）
    abl = {}
    for tag, idx in [("global", slice(0, 512)), ("color", slice(512, None)),
                     ("global+color", slice(0, None))]:
        Xi, Xti = X[:, idx], Ft[:, idx]
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
        o = np.zeros(len(y))
        for tr, te in cv.split(Xi, y):
            m.fit(Xi[tr], y[tr])
            o[te] = decision(m, Xi[te])
        m.fit(Xi, y)
        abl[tag] = {"cv_auc": float(roc_auc_score(y, o)),
                    "test_auc": float(roc_auc_score(y_test, decision(m, Xti)))}
        print("    ablate %-13s CV=%.3f test=%.3f" % (tag, abl[tag]["cv_auc"], abl[tag]["test_auc"]))

    # ---- 无监督对照（只用正常样本）
    pg = nets.patch_feat(g_p)
    allp = np.vstack(pg)
    rng = np.random.default_rng(0)
    if len(allp) > 40000:
        allp = allp[rng.choice(len(allp), 40000, replace=False)]
    bank = MiniBatchKMeans(n_clusters=BANK, batch_size=2048, n_init=3,
                           random_state=0).fit(allp).cluster_centers_.astype(np.float32)
    bank /= (np.linalg.norm(bank, axis=1, keepdims=True) + 1e-9)
    pt = nets.patch_feat(t_p)
    s_patch = patch_scores(pt, bank)
    auroc_patch = roc_auc_score(y_test, s_patch)

    Xg = np.hstack([nets.global_feat(good), color_hist(good)])
    pc = PCA(n_components=32, whiten=True, random_state=0).fit(Xg)
    Zg = pc.transform(Xg)
    auroc_if = roc_auc_score(y_test, -IsolationForest(n_estimators=300, random_state=0).fit(Zg).score_samples(pc.transform(Ft)))
    oc = OneClassSVM(nu=0.1, gamma="scale").fit(Zg)
    auroc_ocsvm = roc_auc_score(y_test, -oc.decision_function(pc.transform(Ft)))
    print("    unsup: patch=%.3f iforest=%.3f ocsvm=%.3f" % (auroc_patch, auroc_if, auroc_ocsvm))

    return {
        "n_train_good": len(good), "n_train_bad": len(bad), "n_test": len(test),
        "n_test_pos": int(y_test.sum()),
        "cv_auc": cv_auc, "best_model": best_name,
        "metrics": metrics, "auroc": float(auroc),
        "ablation": abl,
        "unsup": {"patchcore": float(auroc_patch), "iforest": float(auroc_if),
                  "ocsvm": float(auroc_ocsvm)},
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "_s": (s_test, y_test, s_patch, t_p, pt, bank),
    }


def main():
    nets = Nets()
    out, cache = {}, {}
    for cat in CATS:
        print("== %s ==" % cat)
        r = run_category(cat, nets)
        cache[cat] = r.pop("_s")
        out[cat] = r

    # ---------------- 图 1：分数分布
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35))
    for ax, cat in zip(axes, CATS):
        s, y_test, _, _, _, _ = cache[cat]
        bins = np.linspace(min(s.min(), 0), max(s.max(), 1), 26)
        ax.hist(s[y_test == 0], bins=bins, alpha=0.65, color="0.62", label="normal")
        ax.hist(s[y_test == 1], bins=bins, alpha=0.8, color="0.12", label="anomalous")
        ax.axvline(out[cat]["metrics"]["threshold"], color="k", ls="--", lw=0.8,
                   label="threshold")
        ax.set_xlabel("Predicted anomaly probability")
        ax.set_ylabel("Count")
        ax.set_title("(%s) %s" % ("a" if cat == CATS[0] else "b", cat))
        ax.legend(fontsize=5.8, handletextpad=0.2, borderpad=0.25)
        ax.grid(alpha=0.25, axis="y")
    save_fig(fig, "task2_scores")

    # ---------------- 图 2：ROC
    fig, ax = plt.subplots(figsize=SINGLE)
    for cat, ls in zip(CATS, ["-", "--"]):
        s, y_test, _, _, _, _ = cache[cat]
        fpr, tpr, _ = roc_curve(y_test, s)
        ax.plot(fpr, tpr, ls=ls, color="black",
                label="%s (AUC=%.3f)" % (cat, out[cat]["auroc"]))
    ax.plot([0, 1], [0, 1], ":", color="0.6", lw=0.7)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=6, handletextpad=0.3, borderpad=0.25)
    save_fig(fig, "task2_roc")

    # ---------------- 图 3：监督 vs 无监督
    keys = [("sup", "Supervised\n(ours)"), ("patchcore", "PatchCore\n-lite"),
            ("ocsvm", "One-class\nSVM"), ("iforest", "Isolation\nForest")]
    x = np.arange(len(CATS))
    w = 0.2
    fig, ax = plt.subplots(figsize=SINGLE)
    for i, (k, nm) in enumerate(keys):
        vals = [out[c]["auroc"] if k == "sup" else out[c]["unsup"][k] for c in CATS]
        ax.bar(x + (i - 1.5) * w, vals, width=w, label=nm.replace("\n", " "),
               color=["0.10", "0.35", "0.60", "0.80"][i], edgecolor="none")
        for xi, v in zip(x + (i - 1.5) * w, vals):
            ax.text(xi, v + 0.01, "%.2f" % v, ha="center", fontsize=5)
    ax.set_xticks(x, CATS)
    ax.set_ylabel("Image-level AUROC")
    ax.set_ylim(0.5, 1.12)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(ncol=2, loc="upper center", fontsize=5.8, handletextpad=0.3,
              borderpad=0.25, columnspacing=0.8)
    save_fig(fig, "task2_compare")

    # ---------------- 图 4：缺陷定位热图（无监督 patch 分数，仅示意定位能力）
    cat = CATS[0]
    s, y_test, s_patch, imgs, pt, bank = cache[cat]
    bad_idx = [i for i in range(len(y_test)) if y_test[i] == 1]
    pick = bad_idx[int(np.argmax(s_patch[bad_idx]))]
    img = imgs[pick]
    d = 1.0 - (pt[pick] @ bank.T).max(axis=1)
    side = int(round(np.sqrt(len(d))))
    fig, axes = plt.subplots(1, 2, figsize=(4.5, 2.3))
    axes[0].imshow(img)
    axes[0].set_title("(a) Input image", fontsize=7)
    im = axes[1].imshow(d.reshape(side, side), cmap="inferno")
    axes[1].set_title("(b) Patch anomaly score", fontsize=7)
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
    cb = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    save_fig(fig, "task2_heatmap")

    # ---------------- 图 5：特征消融
    tags = ["global", "color", "global+color"]
    fig, ax = plt.subplots(figsize=SINGLE)
    xx = np.arange(len(tags))
    for i, cat in enumerate(CATS):
        vals = [out[cat]["ablation"][t]["test_auc"] for t in tags]
        ax.bar(xx + (i - 0.5) * 0.36, vals, width=0.36, label=cat,
               color=["0.15", "0.65"][i], edgecolor="none")
        for xi, v in zip(xx + (i - 0.5) * 0.36, vals):
            ax.text(xi, v + 0.008, "%.3f" % v, ha="center", fontsize=5)
    ax.set_xticks(xx, ["ResNet\n(GAP)", "Colour\nhist.", "Both"])
    ax.set_ylabel("Test AUROC")
    ax.set_ylim(0.5, 1.1)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=6, handletextpad=0.3, borderpad=0.25)
    save_fig(fig, "task2_ablation")

    summary = {}
    for cat in CATS:
        summary[cat] = out[cat]
    summary["mean_auroc"] = float(np.mean([out[c]["auroc"] for c in CATS]))
    summary["mean_f1"] = float(np.mean([out[c]["metrics"]["f1"] for c in CATS]))
    summary["mean_auroc_unsup_patch"] = float(np.mean([out[c]["unsup"]["patchcore"] for c in CATS]))
    summary["settings"] = {"resize": SIZE, "patch_size": PATCH_SIZE, "bank": BANK,
                           "cv": "5-fold stratified", "model": "selected by CV AUC"}
    save_json("task2", summary)
    print("  mAUROC=%.4f  mF1=%.4f" % (summary["mean_auroc"], summary["mean_f1"]))


if __name__ == "__main__":
    main()
