# DM-2026-Project

数据挖掘导论 2026 课程大作业，包含四项必做任务和拓展一「跨模态异常检测」。

各任务独立开发。任务 3 已提供[运行说明](task3_weather/README.md)、[七组实验结果](results/task3/metrics.csv)和[独立报告](results/task3/task3-report.pdf)。

## 任务与分工

| 任务 | 负责人 | 结果目录 | 报告章节 |
| --- | --- | --- | --- |
| [任务 1 · 图像无监督聚类](task1_clustering/) | A | [task1](results/task1/) | [task1.tex](report/sections/task1.tex) |
| [任务 2 · 图像异常检测](task2_image_anomaly/) | B | [task2](results/task2/) | [task2.tex](report/sections/task2.tex) |
| [任务 3 · 时间序列预测](task3_weather/) | C | [task3](results/task3/) | [task3.tex](report/sections/task3.tex) |
| [任务 4 · 无监督疾病判断](task4_thyroid/) | A | [task4](results/task4/) | [task4.tex](report/sections/task4.tex) |
| [拓展一 · 跨模态异常检测](extension_cross_modal/) | C 统筹，三人共同讨论 | [extension](results/extension/) | [extension.tex](report/sections/extension.tex) |

## 数据和运行环境

- 原始数据的获取方式与本地目录见[数据说明](data/README.md)。
- [requirements.txt](requirements.txt) 汇总已实现任务的依赖。各任务 README 记录实测环境、安装方法、运行命令及输出位置。
- `common/` 预留给自愿复用的工具。每个任务可以自行选择算法，不依赖其他任务的实现。
- `results/` 存放可提交的实验表格和图。原始数据、模型权重和中间特征分别放在 `data/`、`checkpoints/`、`cache/`，这些目录中的本地内容不提交。

## 运行任务 2

将课程数据解压至 `data/Image_Anomaly_Detection/`，使其中包含 `hazelnut/`、`zipper/` 和 `image_anomaly_labels.json`。在仓库根目录使用 Python 3.12 虚拟环境运行，首次推理需下载预训练权重。

```sh
python -m pip install -r task2_image_anomaly/requirements.txt
python task2_image_anomaly/detect.py
python task2_image_anomaly/figures.py
python task2_image_anomaly/verify.py
```

详见[任务 2 运行说明](task2_image_anomaly/README.md)、[逐图预测](results/task2/predictions.csv)、[分类别指标](results/task2/metrics.csv)和[独立报告](results/task2/task2-report.pdf)。

## 合并约定

从 `main` 新建个人任务分支，例如 `task2/image-anomaly`。提交本人负责的任务目录、结果和对应章节，通过 Pull Request 合并。报告图片放在 `report/figures/`，文件名建议加任务前缀，参考文献统一收录在 [references.bib](report/references.bib)。

## 报告模板

主文件为 [course-report.tex](report/course-report.tex)。使用课程提供的 `course-report-template.zip`，仅将其中的 `styles/`、`fonts/` 和 `bib/` 三个目录解压到 `report/`，保留仓库中的主文件与配置。模板资源仅在本地使用。

安装包含中文支持的 TeX Live 后，在项目根目录运行以下命令。

```sh
cd report
latexmk -pdf course-report.tex
```

最终提交包括报告 PDF、可访问的仓库链接及运行说明、标注实际贡献百分比的分工说明 PDF。
