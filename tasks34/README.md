# 数据挖掘导论 2026 大作业：任务3与任务4

本仓库是“数据挖掘导论 2026”课程大作业中 **任务3（时间序列预测）** 与 **任务4（无监督疾病判断）** 的代码、实验输出和报告。

- 报告 PDF：[`report/数据挖掘导论2026_任务3任务4报告.pdf`](report/数据挖掘导论2026_任务3任务4报告.pdf)
- 报告 Word 源文件：[`report/数据挖掘导论2026_任务3任务4报告.docx`](report/数据挖掘导论2026_任务3任务4报告.docx)
- 代码仓库链接：**待组长推送 GitHub/GitLab 后填写**
- 实验数据：`data/`（课程提供；已随仓库放入以便直接运行）

> 说明：本报告是任务3、任务4专题报告。任务1、任务2由小组其他成员完成，合并时作为独立章节加入小组总报告。小组成员和分工比例见 `report/小组分工说明_待填写.pdf`，提交前请补全姓名、学号和比例，并同步更新报告封面及仓库链接。

## 1. 结果摘要

### 任务3：weather.csv 下一时刻 CO2 预测

- 数据：26200 条 10 min 观测，除时间外 21 个数值列（20 个气象量 + CO2）。
- 预处理：删除 1 个重复时间戳；将 -9999 视为缺测；仅保留 12 个输入时刻与目标时刻的 CO2 均有实际观测、且时间连续的窗口。
- 可用窗口：26129 个；输入窗口为 12×21，目标为下一时刻 CO2。
- 特征：对每个变量在窗口内提取末值、均值、标准差、首值、首末差、最小二乘斜率（21×6=126 维），加小时/年内日序的 sin/cos（4 维），共 130 维。
- 模型：预测残差 `CO2(t) - CO2(t-1)`；岭回归与 5 个随机种子的 MLP 等权集成。
- 时间划分：末尾 20% 为测试集；前 80% 内按 50-60%、60-70%、70-80% 做滚动验证。
- 测试集结果：

| 模型 | MAE (ppm) | RMSE (ppm) | MAPE (%) | R² |
|---|---:|---:|---:|---:|
| 持续性基线 | 1.869 | 3.388 | 0.424 | 0.9776 |
| 岭回归 | 1.819 | 3.259 | 0.413 | 0.9792 |
| MLP 集成 | 1.800 | 3.224 | 0.408 | 0.9797 |
| **Ridge–MLP 等权集成** | **1.782** | **3.219** | **0.404** | **0.9797** |

最终模型的 RMSE 比持续性基线降低约 **5.01%**。

### 任务4：thyroid.zip 无监督疾病判断

- 训练集：1839 个 6 维样本，全部为正常样本。
- 测试集：1933 个样本，其中异常 94 个（4.86%）、正常 1839 个。
- 训练阶段不使用任何测试标签；测试标签仅用于最终评价。
- 对比方法：稳健马氏距离、kNN、LOF、单类 SVM、PCA 重构、GMM、孤立森林。
- 最终方法：孤立森林（300 棵树）与 2 组分 GMM 的经验累积分位秩集成。
- 阈值：训练正常样本最终得分的 99% 分位。
- 测试集结果（阈值=训练正常样本 99% 分位）：

| 模型 | AUROC | AP | F1 | 精确率 | 召回率 | 平衡准确率 |
|---|---:|---:|---:|---:|---:|---:|
| 马氏距离（MCD） | 0.976 | 0.810 | 0.741 | 0.737 | 0.745 | 0.866 |
| kNN（k=40） | 0.978 | 0.808 | 0.737 | 0.729 | 0.745 | 0.865 |
| LOF（k=40） | 0.967 | 0.744 | 0.663 | 0.678 | 0.649 | 0.817 |
| 单类 SVM（RBF） | 0.975 | 0.768 | 0.607 | 0.449 | 0.936 | 0.939 |
| PCA 重构（2 维） | 0.954 | 0.789 | 0.734 | 0.734 | 0.734 | 0.860 |
| GMM（2 组分） | 0.978 | 0.841 | 0.816 | 0.750 | 0.894 | 0.939 |
| 孤立森林（300 树） | 0.980 | 0.811 | 0.825 | 0.800 | 0.851 | 0.920 |
| **IF+GMM 秩集成** | **0.981** | **0.859** | **0.829** | **0.766** | **0.904** | **0.945** |

最终模型 TP=85、FP=26、FN=9、TN=1813；准确率 98.19%，特异度 98.59%。

## 2. 目录结构

```text
dm2026-tasks34/
├── data/
│   ├── weather.csv
│   └── thyroid/
│       ├── train-set.csv
│       └── test-set.csv
├── src/
│   ├── common.py              # 公共工具、路径和绘图风格
│   ├── task3_weather.py       # 任务3完整流水线
│   ├── task4_thyroid.py       # 任务4完整流水线
│   ├── build_report.py        # 根据 outputs 生成报告 DOCX
│   └── build_division.py      # 生成小组分工说明（可填写模板）
├── outputs/
│   ├── figures/               # 报告和实验图片
│   ├── weather_results.json
│   ├── weather_test_predictions.csv
│   ├── weather_test_metrics.csv
│   ├── weather_rolling_validation.csv
│   ├── thyroid_results.json
│   ├── thyroid_test_predictions.csv
│   ├── thyroid_method_comparison.csv
│   ├── thyroid_threshold_tradeoff.csv
│   └── thyroid_feature_stats.csv
├── report/
│   ├── 数据挖掘导论2026_任务3任务4报告.pdf
│   ├── 数据挖掘导论2026_任务3任务4报告.docx
│   ├── 小组分工说明_待填写.pdf
│   └── 小组分工说明_待填写.docx
├── run_all.py
├── requirements.txt
└── README.md
```

## 3. 环境配置

推荐 Python 3.12（Windows x64 已验证）。在仓库根目录执行：

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

主要依赖及版本：

- numpy 2.3.5
- pandas 3.0.1
- scikit-learn 1.10.0
- matplotlib 3.11.2
- python-docx 1.2.0
- scipy 1.18.1

`requirements.txt` 中列出了完整的直接依赖和版本。代码中固定了随机种子，并把 BLAS 线程数设为 1，以便报告数值可复现；在普通 CPU 上任务3大约需要 1–3 分钟，任务4数秒。

## 4. 运行方法

### 4.1 分别运行

```bash
# 任务3：weather.csv
python src/task3_weather.py --weather data/weather.csv --out outputs

# 任务4：thyroid
python src/task4_thyroid.py --thyroid-dir data/thyroid --out outputs

# 根据 outputs 重新生成报告 Word 源文件
python src/build_report.py --repo-url "https://github.com/<org>/<repo>"

# 生成小组分工说明可填写模板
python src/build_division.py
```

### 4.2 一键运行

```bash
python run_all.py
```

`run_all.py` 会依次执行任务3、任务4，并调用报告生成脚本。报告 PDF 的导出使用支持 DOCX 的 LibreOffice：

```bash
# 任选一种可用的 LibreOffice / WPS 方式将 DOCX 导出为 PDF
```

本仓库中已提供导出的报告 PDF，通常无需重新导出。

## 5. 方法与实现要点

### 任务3

1. **清洗与对齐**：重复时间戳去重；-9999 转 NaN；特征列线性插值；CO2 保留“是否为原始观测”的掩码；窗口要求 13 个 CO2 全部有观测且时间间隔均为 10 min。
2. **无泄漏标准化**：`StandardScaler` 只在训练窗口上拟合。
3. **特征摘要**：每个变量 6 个窗口统计量 + 4 个时间特征；避免直接把 252 维原始窗口送入模型造成过拟合。
4. **残差学习**：目标为 `y(t) - CO2(t-1)`，最终预测为 `CO2(t-1) + 残差预测`。
5. **集成**：岭回归（α=100）与 5 种子 MLP（128-64，ReLU，early stopping）输出等权平均。
6. **时间验证**：滚动验证块 50-60%、60-70%、70-80%；最后 20% 只做最终测试。

### 任务4

1. **仅正常样本训练**：所有标准化器、检测器和阈值均只拟合训练正常样本。
2. **多方法比较**：马氏距离（MCD）、kNN、LOF、One-Class SVM、PCA 重构、GMM、孤立森林。
3. **最终方法**：Isolation Forest 与 2 组分 GMM 的秩集成；两种得分各自映射为相对训练正常样本的经验累积概率后取平均。
4. **统一阈值**：训练正常样本最终得分的 99% 分位；测试标签只用于最终指标和误判分析。

## 6. 可复现性说明

- 随机种子：MLP 为 11/23/37/53/71；孤立森林、GMM、MCD 等为 42。
- 线程：`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`。
- 数据、代码、输出和报告都保存在仓库内；报告中的数值来自 `outputs/` 下的 JSON/CSV。
- 如果重跑后数值因库版本不同而略有差异，以 `outputs/` 中当前生成的结果为准。

## 7. 待提交前人工补充

1. 将本仓库推送到 GitHub/GitLab，并把链接填入本 README、报告第5节及最终提交说明。仓库目录已初始化本地 Git（分支 `main`），尚未关联远程；在已安装 Git 的环境中，可使用 `git remote add origin <仓库链接>` 和 `git push -u origin main` 推送。
2. 在 `report/小组分工说明_待填写.docx` 中填写成员姓名、学号、分工比例与承担工作，导出最终 PDF，并删除“待填写”。
3. 若报告封面需要成员姓名，可在 `src/build_report.py` 中修改作者/单位段落，或直接在 Word 源文件中编辑后重新导出 PDF。
