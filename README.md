# 数据挖掘导论 2026 大作业 · 代码与实验

本仓库实现《数据挖掘导论》课程大作业的四个必做任务。当前已交付**任务一（图像无监督聚类）**与
**任务二（图像异常检测）**，由孙岩（23371379）完成；任务三（时序预测）与任务四（疾病判断）
由汪昊（24373077）完成，对应脚本见 `task3_forecast.py`、`task4_thyroid.py`（若存在）。

## 1. 目录结构

```
代码/
├── common.py              # 公共路径、绘图样式、结果保存工具
├── task1_clustering.py    # 任务一：图像无监督聚类
├── task2_anomaly.py       # 任务二：图像异常检测（有监督主线 + 无监督对照）
├── fig_pipeline.py        # 任务二方法流程图（matplotlib 绘制）
├── requirements.txt       # 依赖清单
├── data/                  # 数据集（需自行放置，见第 2 节；不随仓库提交）
└── results/
    ├── task1.json         # 任务一全部指标
    ├── task2.json         # 任务二全部指标
    ├── task1_features.npz # 任务一特征缓存（首次运行自动生成）
    └── figures/           # 全部插图，每张同时提供 .pdf（报告用）与 .png（预览用）
```

## 2. 数据准备

将课程提供的压缩包解压到 `data/` 下，形成如下结构（路径名不要改，脚本按此读取）：

```
data/
├── Cluster/
│   ├── dataset/            # 001.png ... 600.png
│   └── cluster_labels.json
└── Image_Anomaly_Detection/
    ├── hazelnut/{train/good, train/bad, test}/
    ├── zipper/{train/good, train/bad, test}/
    └── image_anomaly_labels.json
```

macOS 解压产生的 `__MACOSX/` 目录可以忽略。脚本不会写入 `data/`。

## 3. 环境

实测环境：Windows 11 + Python 3.13.16（CPU 计算，无需 GPU）。

```bash
pip install -r requirements.txt
```

主要依赖及实测版本：numpy 2.5.5、scikit-learn 1.10.0、torch 2.16.0+cpu、
torchvision 0.29.2+cpu、matplotlib 3.11.2、Pillow 13.0.0。
任务一、任务二使用 ImageNet 预训练的 ResNet18 权重，首次运行会自动下载
（`torchvision` 官方地址，约 45 MB）并缓存到 `~/.cache/torch/hub/checkpoints/`，
之后可离线运行。

## 4. 运行

在 `代码/` 目录下依次执行：

```bash
python task1_clustering.py    # 任务一，CPU 约 1~2 分钟（首次提取特征约 3 分钟）
python task2_anomaly.py      # 任务二，CPU 约 5~10 分钟
python fig_pipeline.py       # 任务二流程图，CPU 约 2 秒
```

所有随机过程固定 `random_state=0`（K-Means 的 `n_init=20` 也固定种子），
重复运行结果完全一致。输出会覆盖写入 `results/`，终端同时打印关键指标。

## 5. 方法要点（便于对照报告）

**任务一**：图像统一缩放到 128×128，提取四种手工特征（灰度像素 1024 维、颜色直方图 144 维、
HOG 576 维、梯度纹理 32 维）并做拼接；Z-score 标准化后 PCA 降到 50 维；
k-means++ 初始化、`k=6`、`n_init=20`。标签只在评估阶段读取。脚本还包含
六种特征的消融、`k=1..10` 的肘部与轮廓曲线、分辨率（8→128）与高斯噪声（σ=0→0.4）两组退化实验。

**任务二**：主线用 ResNet18 全局平均池化特征（512 维）+ 颜色直方图（96 维），
5 折分层交叉验证在逻辑回归 / RBF-SVM / 随机森林中选模型，
用袋外预测按最大 F1 确定阈值，再在测试集上评估一次；
对照线仅用 200 张正常样本，实现 PatchCore-lite 记忆库（layer2 patch 特征 + 3000 个聚类中心，
图像分数取最大最近邻距离）、单类 SVM、孤立森林三种无监督方法，
另做「仅全局 / 仅颜色 / 全局+颜色」的特征消融。

## 6. 结果文件

`results/task1.json` 与 `results/task2.json` 是报告中所有数字的唯一来源，
字段名与方法名一一对应；`results/figures/` 中的 `.pdf` 已被报告
`课程报告工程/figures/` 引用（报告正文只引用 pdf 版本）。

## 7. 作者与分工

| 姓名 | 学号 | 负责内容 |
| --- | --- | --- |
| 孙岩 | 23371379 | 任务一（图像聚类）、任务二（异常检测），报告统稿 |
| 汪昊 | 24373077 | 任务三（时序预测）、任务四（疾病判断），代码整理与复现 |

数据挖掘导论 2026 课程大作业，两人组，工作量各 50%。

## 8. 关键结果速览

- 任务一：轮廓系数 0.644，NMI / ARI / 纯度均为 1.000，6 个簇与 6 个真实类别一一对应。
- 任务二：hazelnut 测试集 AUROC 0.9967 / F1 0.938，zipper AUROC 0.9875 / F1 0.897，
  两类平均 mAUROC 0.9921、mF1 0.917；仅用正常样本的 PatchCore-lite 对照平均 AUROC 0.971。

