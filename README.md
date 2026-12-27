# 数据挖掘导论 2026 大作业 · 代码与实验

本仓库实现《数据挖掘导论》课程大作业的**四个必做任务**（两人组，未做拓展任务）：

| 任务 | 内容 | 数据 | 完成人 |
| --- | --- | --- | --- |
| 任务一 | 图像无监督聚类 | `Cluster/`（600 张图，6 类） | 孙岩 |
| 任务二 | 工业图像异常检测 | `Image_Anomaly_Detection/`（hazelnut、zipper） | 孙岩 |
| 任务三 | 时间序列预测（下一时刻 CO₂） | `weather.csv` | 汪昊 |
| 任务四 | 无监督疾病判断 | `thyroid/`（train-set、test-set） | 汪昊 |

任务一、二的脚本在仓库根目录，任务三、四的脚本在 `tasks34/src/`，两套代码各自独立可运行。
本文所有数字与课程报告《实现报告》正文一一对应。

## 1. 目录结构

```
代码/
├── common.py                  # 任务一、二共用：路径、绘图样式、结果保存
├── task1_clustering.py        # 任务一：图像无监督聚类
├── task2_anomaly.py           # 任务二：图像异常检测（有监督主线 + 无监督对照）
├── fig_pipeline.py            # 任务二方法流程图（matplotlib 绘制）
├── results/                   # 任务一、二的全部指标与插图
│   ├── task1.json
│   ├── task2.json
│   └── figures/               # 每张插图同时提供 .pdf（报告用）与 .png（预览用）
├── tasks34/
│   ├── src/
│   │   ├── common.py          # 任务三、四共用（与根目录 common.py 无关，同名不同内容）
│   │   ├── task3_weather.py   # 任务三：窗口统计摘要 + 残差学习
│   │   ├── task4_thyroid.py   # 任务四：7 个单类方法 + IF/GMM 秩集成
│   │   ├── supp_task3_baselines.py  # 补充基线：HistGradientBoosting 与单层 LSTM
│   │   └── fig_tasks34.py     # 报告用 6 张矢量图（需数据，可选）
│   ├── outputs/               # 任务三、四的全部指标（json/csv）与测试集预测
│   ├── README.md              # 任务三、四的详细方法说明（原始版本）
│   └── data/                  # 数据（需自行放置，见第 2 节；不随仓库提交）
├── data/                      # 任务一、二数据（需自行放置，见第 2 节；不随仓库提交）
└── requirements.txt
```

## 2. 数据准备

数据按课程提供的压缩包原样放置即可，**不随仓库提交**（体积大，且作业说明要求只交代码）。

```
data/                                  # 供 task1_clustering.py / task2_anomaly.py
├── Cluster/
│   ├── dataset/                       # 001.png ... 600.png
│   └── cluster_labels.json
└── Image_Anomaly_Detection/
    ├── hazelnut/{train/good, train/bad, test}/
    ├── zipper/{train/good, train/bad, test}/
    └── image_anomaly_labels.json

tasks34/data/                          # 供 tasks34/src/*.py
├── weather.csv                        # 26 200 行 × 22 列
└── thyroid/
    ├── train-set.csv                  # 1 839 行 × 6 列（全为正常样本）
    └── test-set.csv                   # 1 933 行 × 7 列（含 label）
```

macOS 解压产生的 `__MACOSX/` 目录可以忽略。脚本不会写入 `data/`。
任务三、四的脚本用 `ROOT / "data"` 定位数据，`ROOT` 为 `tasks34/`，因此路径必须如上。

## 3. 环境

实测环境：Windows 11 + Python 3.13.16（纯 CPU，无需 GPU）。

```bash
pip install -r requirements.txt
```

主要依赖及实测版本：numpy 2.5.5、scikit-learn 1.10.0、torch 2.16.0+cpu、
torchvision 0.29.2+cpu、matplotlib 3.11.2、Pillow 13.0.0。
任务一、二使用 ImageNet 预训练的 ResNet18 权重，首次运行会自动下载
（torchvision 官方地址，约 45 MB）并缓存到 `~/.cache/torch/hub/checkpoints/`，之后可离线运行。
任务三、四的 LSTM 与 MLP 用 torch 实现，同样在 CPU 上运行。

## 4. 运行

任务一、二（在 `代码/` 下）：

```bash
python task1_clustering.py    # CPU 约 1~2 分钟（首次提特征约 3 分钟）
python task2_anomaly.py       # CPU 约 5~10 分钟
python fig_pipeline.py        # 方法流程图，约 2 秒
```

任务三、四（在 `tasks34/src/` 下，或加 `--weather` / `--thyroid-dir` / `--out` 指定路径）：

```bash
python task3_weather.py            # 任务三：约 6~10 分钟（5 个种子的 MLP + 滚动验证）
python supp_task3_baselines.py     # 补充基线 HistGB / LSTM：约 30 秒
python task4_thyroid.py            # 任务四：约 1~2 分钟
python fig_tasks34.py --outputs ../outputs --figures ../outputs/figures --weather ../data/weather.csv
```

任务三的 MLP 用 5 个随机种子等权集成，种子固定；任务四的孤立森林固定 `random_state=0`，
重复运行结果完全一致（已实测：`supp_task3_baselines.py` 两次运行输出完全相同）。
输出覆盖写入 `results/` 与 `tasks34/outputs/`，终端同时打印关键指标。

## 5. 方法要点（便于对照报告）

**任务一**：图像统一缩放到 128×128，提取四种手工特征（灰度像素 1024 维、颜色直方图 144 维、
HOG 576 维、梯度纹理 32 维）并拼接；Z-score 标准化后 PCA 降到 50 维；
k-means++ 初始化、`k=6`、`n_init=20`。标签只在评估阶段读取。脚本还包含
六种特征的消融、`k=1..10` 的肘部与轮廓曲线、分辨率（8→128）与高斯噪声（σ=0→0.4）两组退化实验。

**任务二**：主线用 ResNet18 全局平均池化特征（512 维）+ 颜色直方图（96 维），
5 折分层交叉验证在逻辑回归 / RBF-SVM / 随机森林中选模型，用袋外预测按最大 F1 确定阈值，
再在测试集上评估一次；对照线仅用 200 张正常样本，实现 PatchCore-lite 记忆库
（layer2 patch 特征 + 3000 个聚类中心，图像分数取最大最近邻距离）、单类 SVM、孤立森林，
另做「仅全局 / 仅颜色 / 全局+颜色」的特征消融。

**任务三**：不做 252 维原始窗口的端到端拟合，而是先把 12 个时刻 × 21 个气象量压成
130 维窗口摘要（6 个统计量 × 21 个量 + 时刻的 sin/cos + 末值与斜率），
让模型学习“相对持久性预测（下一时刻 CO₂ = 当前 CO₂）的残差”，
即 `ŷ(t+1) = CO₂(t) + f(x_{t−11..t})`。主模型为岭回归（α=100）与 5 个种子 MLP（130-128-64-1）
的等权集成；另实现 HistGB、单层 LSTM 两个真实基线，并在训练段内做 50-60% / 60-70% / 70-80%
三个滚动验证。CO₂ 缺失值用线性插值（不填 −9999），只保留 12 个 CO₂ 全为真实观测的窗口。

**任务四**：训练集全部是正常样本，按单类判别处理。实现 7 个候选：鲁棒马氏距离、kNN、LOF、
单类 SVM（RBF，ν=0.1）、PCA 重构误差、2 组分全协方差 GMM、300 棵树的孤立森林；
最终方法把孤立森林与 GMM 的得分各自映射为“相对训练正常样本的经验累积概率”后等权平均
（秩集成），阈值取训练正常样本得分的 99% 分位（τ=0.9851）。测试标签只在最后算指标时使用，
未参与选模型与定阈值。

## 6. 结果文件

- `results/task1.json`、`results/task2.json`：任务一、二全部数字的唯一来源。
- `tasks34/outputs/weather_results.json`：任务三主结果（各模型测试指标、滚动验证、混淆的残差统计）。
- `tasks34/outputs/weather_extra_baselines.json`：HistGB 与 LSTM 两个基线的指标。
- `tasks34/outputs/weather_test_predictions.csv`：测试段逐时刻的真实值 / 持久性 / 岭回归 / MLP / 集成预测。
- `tasks34/outputs/thyroid_results.json`：任务四 8 个方法的 AUROC/AP/P/R/F1/混淆矩阵与阈值扫描。
- `tasks34/outputs/thyroid_*.csv`：方法对比表、阈值权衡表、特征统计、测试集逐样本得分。
- 报告 `课程报告工程/figures/` 中引用的 `task1_*`、`task2_*`、`task3_*`、`task4_*` PDF 均由本仓库脚本生成，
  报告正文只引用 pdf 版本。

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
- 任务三：岭回归 + MLP 集成在测试段（5 226 个窗口）RMSE 3.219 ppm、MAE 1.782 ppm、R² 0.9797，
  较持久性基线（RMSE 3.388）降低 5.01%；HistGB 3.370、LSTM 3.299、岭回归 3.259、MLP 3.224。
- 任务四：IF + GMM 秩集成在测试集（1 933 条，94 条患病）AUROC 0.981、AP 0.859、F1 0.829、
  准确率 98.19%（TP 85 / FP 26 / FN 9 / TN 1813），优于单类 SVM 的 F1 0.607 与孤立森林的 0.825。
