# 任务 3 · 气象站 CO₂ 单步预测

负责成员 C。输入过去两小时的 12 组观测，每组 21 个指标（含历史 CO₂）。输出 10 分钟后的 CO₂ 浓度，单位 ppm。完整实验可在 CPU 上运行，其他任务的代码和数据均不参与。

[独立报告](../results/task3/task3-report.pdf) · [章节源文件](../report/sections/task3.tex) · [指标表](../results/task3/metrics.csv) · [逐时预测与误差](../results/task3/predictions.csv)

## 复现

在项目根目录执行。将课程原始文件放在 `data/weather.csv`，保留原始列名和时间戳。本机实测 Windows、Python 3.13.3、PyTorch 2.10.0 CPU。建议使用独立虚拟环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r task3_weather/requirements.txt
.\.venv\Scripts\python.exe task3_weather/main.py
.\.venv\Scripts\python.exe -m unittest discover -s task3_weather -v
```

在 Linux 或 macOS 下将解释器替换为 `.venv/bin/python`。绘图需要微软雅黑、Noto Sans CJK SC 或其他受支持的中文字体。普通运行会更新结果 CSV、JSON 和图像，PDF 由 LaTeX 另行生成。

- `--data PATH` 指定其他位置的课程 CSV。
- `--out DIR --figures DIR` 将结果和图像写到自定义目录，便于另存复跑结果。
- `--no-plots` 仅训练和评价，适用于无中文字体的服务器。
- `--plots-only` 读取已有实验结果重绘图表。原始 CSV 的 SHA-256 须与实验记录一致。
- 测试命令使用默认数据与结果目录，验证滑动窗口、缺失值、时间划分、训练集标准化、逐时预测、评价指标和分组统计。

## 实验口径

去重后恢复 10 分钟网格，将 `-9999` 标为缺失。任何历史输入或目标浓度无效的样本均被排除。共保留 **26,053** 个窗口，按目标时间依次划分为训练 18,237、验证 3,908、测试 3,908。测试从 2020-06-03 12:20 开始，至 2020-07-01 00:00 结束。

每次预测可以使用刚刚观测到的历史值，模型参数固定。相邻窗口允许共享已知历史，未来的 21 项观测均不作为预测输入。每个滞后位置与指标使用训练集均值、标准差。Ridge 和 XGBoost 使用 252 维向量，GRU 使用 12 × 21 序列。

**直接预测**学习下一时刻的浓度。**Delta** 学习下一时刻相对最新实测值的变化量，然后加回最新值。两组使用相同的时间划分和候选参数范围，各自按验证 RMSE 选参数。固定种子 2026，跨硬件或依赖版本可能有细微浮动。

## 实测结果

| 方法 | 验证 RMSE | 测试 MAE | 测试 RMSE | 测试 R² |
| --- | ---: | ---: | ---: | ---: |
| 持续性预测 | 2.9436 | 1.9623 | 3.5184 | 0.9780 |
| Ridge | 2.7891 | 1.9409 | 3.4113 | 0.9794 |
| XGBoost | 3.1541 | 3.5996 | 6.1293 | 0.9334 |
| GRU | 2.7980 | 2.4935 | 4.3326 | 0.9667 |
| Ridge-Delta | 2.7886 | 1.9399 | 3.4108 | 0.9794 |
| XGBoost-Delta | 2.7471 | **1.8481** | **3.3476** | **0.9801** |
| GRU-Delta | **2.7290** | 1.8867 | 3.4131 | 0.9793 |

**验证集选定 GRU-Delta**，其测试 MAE、RMSE 相比持续性预测下降 3.85%、2.99%。在这段测试期内，XGBoost-Delta 的测试 MAE、RMSE 最低。保留验证选择，不用测试排名重新调参。

![七组实验误差对比](../report/figures/task3_comparison.png)

10 分钟内实测浓度变化至少 5 ppm 的样本占 10.9%，贡献了 GRU-Delta 测试误差平方和的 78.1%。6 月 18 日 04:50 的单步下降达 39.4 ppm，模型仅预判下降 3.68 ppm。该分组只用于事后诊断。

![实测与滚动预测](../report/figures/task3_predictions.png)

## 文件索引

| 文件 | 内容 |
| --- | --- |
| [preprocess.py](preprocess.py) | 规则时间网格、有效窗口、按时间划分与标准化 |
| [train.py](train.py) | 基线、Ridge、XGBoost、GRU 和两类学习目标 |
| [evaluate.py](evaluate.py) | 误差、变化幅度分组、训练浓度范围外的诊断 |
| [visualization.py](visualization.py) | 8 张图，保存到 [report/figures](../report/figures/) |
| [experiment.json](../results/task3/experiment.json) | 数据指纹、异常记录、划分、参数和选定模型 |
| [search.csv](../results/task3/search.csv)、[gru_history.csv](../results/task3/gru_history.csv) | 候选参数验证误差、GRU 各轮训练及验证 RMSE |
| [change_groups.csv](../results/task3/change_groups.csv)、[range_check.csv](../results/task3/range_check.csv) | 平稳与突变时段对比、超出训练集浓度范围的误差 |

逐时预测表中 `timestamp` 是目标时间，`actual` 是实测浓度，`*_error` 等于预测值减去实测值。全部误差以 ppm 表示，R² 和误差平方和占比无量纲。

## 编译报告

按[项目首页](../README.md)准备课程模板资源后，进入 `report/`。独立报告与小组报告引用同一份章节，实验图已随仓库提供。

```powershell
cd report
latexmk -pdf -outdir=build-course-report task3-report.tex
Copy-Item build-course-report/task3-report.pdf ../results/task3/task3-report.pdf
latexmk -pdf -outdir=build-course-report course-report.tex
```
