# 拓展一 · 跨模态异常检测

[独立报告](../results/extension/extension-report.pdf) · [章节](../report/sections/extension.tex) · [指标](../results/extension/metrics.csv) · [预测](../results/extension/predictions.csv)

## 运行

在项目根目录使用 Python 3.13。将课程原始的 Image_Anomaly_Detection.zip 与 thyroid.zip 放在 data 下，无需解压。若数据包位于项目旁的 DM_2026_Dataset，可给 main.py 添加参数 --data ../DM_2026_Dataset。

```sh
python -m pip install -r extension_cross_modal/requirements.txt
python extension_cross_modal/main.py
python extension_cross_modal/compare.py
```

main.py 从原始压缩包独立生成两张 CSV 表，不依赖任务 2、4 的代码。compare.py 复核样本数、标签一致性、判定阈值、AUROC 与 AP，重绘 PR 曲线。甲状腺样本编号从测试文件首条数据的 0 开始。

## 实验说明

只用正常训练样本，每组按约 8:2 划分拟合与校准样本，种子 42。图像为 640 维分块特征，表格为 6 维数值。比较平均 5 近邻距离与 300 棵树的孤立森林。各组独立标准化并以正常校准分数的第 95 百分位为阈值。分数严格超过阈值才判为异常，1 表示异常。

| 数据 | KNN AUROC | IF AUROC | KNN 检出 | IF 检出 |
| --- | ---: | ---: | ---: | ---: |
| 榛子 | 0.6083 | 0.1850 | 6/15 | 1/15 |
| 拉链 | 0.7688 | 0.7771 | 3/15 | 1/15 |
| 甲状腺 | 0.9767 | 0.9808 | 88/94 | 88/94 |

![精确率与召回率](../report/figures/extension_pr.png)

可以复用检测与校准规则。不同模态仍需各自的正常样本库和表示方法。图像的整图统计对局部缺陷表现有限，本实验没有进行跨模态参数迁移。

## 报告

按项目首页准备本地课程模板资源后，在 report 目录执行以下命令。独立报告和总报告共用 sections/extension.tex。

```powershell
latexmk -pdf -outdir=build-course-report extension-report.tex
Copy-Item build-course-report/extension-report.pdf ../results/extension/extension-report.pdf
latexmk -pdf -outdir=build-course-report course-report.tex
```
