# 任务 4 · 无监督疾病判断

[小组代码仓库](https://github.com/Kkkkula-dot/DM-2026-Project) · [数据说明](../data/README.md) · [结果](../results/task4/) · [报告](../report/sections/task4.tex)

将课程资料中的 thyroid.zip 原样放在 data/thyroid.zip。无需准备其他任务的数据。已安装任务 1 或任务 4 的依赖时可跳过安装步骤。

使用 Python 3.12（实测 3.12.14），在仓库根目录执行。

Windows PowerShell

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r task4_thyroid/requirements.txt
~~~

macOS / Linux
~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r task4_thyroid/requirements.txt
~~~

Windows 双击 run_task4.bat，也可在仓库根目录执行以下命令。
~~~powershell
.\.venv\Scripts\python.exe run.py task4
~~~

已激活环境时可直接运行以下命令。
~~~sh
python task4_thyroid/main.py data/thyroid.zip
~~~

## 输出与复现

输入为压缩包内 thyroid/train-set.csv 和 thyroid/test-set.csv，前六列是特征，测试末列为标签。不要把原始数据提交到仓库。

- results/task4/predictions.csv 按原始测试顺序从 1 编号，label 为真值，score 越大越异常，pred 为主阈值下的预测（1 患病，0 正常）。
- results/task4/metrics.csv 含三种方法各三个分位数。用 score > threshold 可重建每组预测。TN、FP、FN、TP 分别为正确排除、误报、漏报、正确检出。末列 Accuracy 为准确率 (TN + TP) / (TN + FP + FN + TP)，以 0 到 1 的小数保存。
- report/figures/task4.png 为报告配图。重跑将覆盖两个 CSV 和配图。
