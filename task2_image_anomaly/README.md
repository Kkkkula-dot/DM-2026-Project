# 任务 2 · 榛子与拉链图像异常检测

[独立报告](../results/task2/task2-report.pdf) · [小组仓库](https://github.com/Kkkkula-dot/DM-2026-Project) · [第 3 章源码](../report/sections/task2.tex) · [分类别指标](../results/task2/metrics.csv) · [逐图预测](../results/task2/predictions.csv)

## 复现实验

以下命令均在包含 `task2_image_anomaly/` 的项目根目录运行。实测环境为 Windows x64、Python 3.12.16、CPU，使用 8 个 PyTorch 线程。依赖为 torch 2.10.0、torchvision 0.25.0、NumPy 2.2.6、Pillow 11.2.1、scikit-learn 1.8.0、Matplotlib 3.10.3。建议单独建环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r task2_image_anomaly/requirements.txt
.\.venv\Scripts\python.exe task2_image_anomaly/detect.py
.\.venv\Scripts\python.exe task2_image_anomaly/figures.py
.\.venv\Scripts\python.exe task2_image_anomaly/verify.py
```

Linux 或 macOS 将解释器改为 `.venv/bin/python`。如已通过根目录的 `requirements.txt` 安装所有依赖，可直接运行三个脚本。只想复核仓库中已有的预测时，放好课程数据后单独运行 `verify.py` 即可。

首次推理会由 torchvision 下载 [ResNet-18 的 ImageNet 权重](https://download.pytorch.org/models/resnet18-f37072fd.pth)，约 45 MB。离线环境将该文件放到 `TORCH_HOME/hub/checkpoints/`，其中 `TORCH_HOME` 为指定的缓存根目录。SHA-256 为 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`。有兼容 CUDA 版 PyTorch 时可为 detect.py 加 `--device cuda`，不同硬件的浮点结果可能略有变化。

## 课程数据

按[数据说明](../data/README.md)将 `data/Image_Anomaly_Detection.zip` 解压至 `data/`，保留原文件名与目录关系，忽略 `__MACOSX` 目录。三条命令均支持 `--data "实际路径"` 指向下图根目录。默认在项目内的 `data/` 和与项目并列的 `DM_2026_Dataset/` 下查找，允许解压多套一层同名目录。

```text
Image_Anomaly_Detection/
  image_anomaly_labels.json
  hazelnut/
    train/good/    200 PNG
    train/bad/      50 PNG
    test/           55 PNG
  zipper/
    train/good/    200 PNG
    train/bad/      50 PNG
    test/           47 PNG
```

## 方法与评价

- 每类用固定种子 2026 将 200 张正常训练图分成 150 张建库和 50 张校准。50 张训练异常图仅用于阈值校准。测试标签在两类预测都完成后读取。
- 冻结 ResNet-18，取 layer2、layer3 特征，经局部均值池化、空间对齐、分层归一化和拼接，得到 40 × 40 个 384 维向量。局部方法为 PatchCore 的简化变体，每张正常图固定随机抽取 128 个位置建库，取最大 5 个最近邻欧氏距离的均值。整图对照将同一特征图先做空间平均再归一化，使用最近正常整图距离。
- 两个类别和两种方法各自在校准集最大化平衡准确率，并列时取更高阈值。分数达到阈值判为异常。分数是距离，不代表概率。AUROC 与 AP 衡量排序，召回率、精确率和 F1 等按固定阈值计算。
- 原始方法见 [He 等，CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf) 和 [Roth 等，CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)。

| 测试类别 | 方法 | AUROC | AP | 召回率 | F1 | 检出 | 误报 | 漏报 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 榛子 | 整图 | 0.7233 | 0.6723 | 0.6667 | 0.5714 | 10/15 | 10 | 5 |
| 榛子 | 局部 | 1.0000 | 1.0000 | 0.9333 | 0.9655 | 14/15 | 0 | 1 |
| 拉链 | 整图 | 0.9729 | 0.9533 | 1.0000 | 0.7692 | 15/15 | 9 | 0 |
| 拉链 | 局部 | 0.9375 | 0.8683 | 0.9333 | 0.7568 | 14/15 | 8 | 1 |

## 输出与合稿

- `results/task2/predictions.csv` 每张测试图一行。label 是真值，local 和 global 分别对应局部方法和整图对照，score 是异常分数，threshold 是判定阈值，pred 是预测。0 表示正常，1 表示异常。用 category 和 filename 联合识别样本。
- `results/task2/train_split.csv` 记录 500 张训练图的用途，`calibration.csv` 记录其中 200 张校准图的结果，`metrics.csv` 分别汇总校准与测试指标。报告取 split 为 test 的四行。
- `results/task2/heatmaps.npz` 以类别为键，每类按预测表内顺序保存 40 × 40 距离图。运行 verify.py 可复核数据划分、标签、阈值、预测、分数及指标，无需下载权重。避免使用 Python 的 -O 选项，以保留检查断言。
- `report/figures/task2_scores.png` 与 `task2_cases.png` 为报告用图。案例依次为两类各自得分最低的正常图、最高的异常图、最高的正常图和最低的异常图。只有图像标签，热力图仅供定性分析。
- 重新运行实验会更新结果和图片，报告中的表格和文字需要同步核对。

## 报告编译

按[项目首页](../README.md)准备课程模板和中文 TeX 环境。独立报告和总报告共用 `sections/task2.tex`、`figures/` 和 `references.bib`。从仓库根目录运行下列命令。

```powershell
cd report
latexmk -pdf -outdir=build-course-report task2-report.tex
Copy-Item build-course-report/task2-report.pdf ../results/task2/task2-report.pdf
latexmk -pdf -outdir=build-course-report course-report.tex
```

**中文摘要可用句**　局部特征近邻检测在榛子和拉链上均检出 14/15 张异常图，分别误报 0 张和 8 张。榛子的 F1 从整图对照的 0.5714 提升到 0.9655，拉链则受布面亮点和边缘响应影响，局部方法未超过整图对照。

**English abstract**　Local nearest-neighbor matching detected 14 of 15 defects in each category, with no false positives for hazelnuts and eight for zippers. It improved hazelnut F1 from 0.5714 to 0.9655 but did not outperform the global baseline on zippers.
