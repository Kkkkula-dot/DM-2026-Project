# 任务 1 · 图像无监督聚类

[小组代码仓库](https://github.com/Kkkkula-dot/DM-2026-Project) · [数据说明](../data/README.md) · [结果](../results/task1/) · [报告](../report/sections/task1.tex)

将课程资料中的 Cluster.zip 原样放在 data/Cluster.zip。无需准备其他任务的数据。已安装任务 1 或任务 4 的依赖时可跳过安装步骤。

使用 Python 3.12（实测 3.12.14），在仓库根目录执行。

Windows PowerShell

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r task1_clustering/requirements.txt
~~~

macOS / Linux
~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r task1_clustering/requirements.txt
~~~

Windows 双击 run_task1.bat，也可在仓库根目录执行以下命令。
~~~powershell
.\.venv\Scripts\python.exe run.py task1
~~~

已激活环境时可直接运行以下命令。
~~~sh
python task1_clustering/main.py data/Cluster.zip
~~~

## 输出与复现

原始数据和虚拟环境不上传仓库。程序先读取 Cluster/dataset/*.png，仅在评价时读取 Cluster/cluster_labels.json。每次运行覆盖以下同名结果，耗时和簇编号可能随环境变化。

- results/task1/assignments.csv 保存 41 次划分，列名由方法和种子组成，Ward 的 -1 表示无随机初始化。
- results/task1/metrics.csv 记录各次外部指标、轮廓系数和拟合秒数。报告取各方法算术均值。
- results/task1/clusters.csv 为 Fusion_0 主实验逐图结果，cluster 是原簇号，matched_class 是评价时匹配的类名。cross.csv 末行为各簇样本数。
- report/figures/task1_examples.png 和 task1_results.png 为样例与结果图。样例来自课程数据，仅供课程报告使用。
