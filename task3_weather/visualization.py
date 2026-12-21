"""基于固定的实验结果出图，图中单位为 ppm。"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from preprocess import TARGET

INK, BLUE, TEAL, RED, LIGHT = "#15293C", "#345C9E", "#007F73", "#BD4A29", "#E4EBEF"


def setup():
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    options = ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
               "PingFang SC", "SimHei", "WenQuanYi Zen Hei"]
    family = next((f for f in options if f in fonts), None)
    if not family:
        raise RuntimeError("绘图需要可用的中文字体，例如 Noto Sans CJK SC 或微软雅黑。")
    mpl.rcParams.update({
        "font.family": family, "font.size": 10, "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#AEBDC9",
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 9,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.axisbelow": True, "grid.color": LIGHT, "legend.frameon": False,
        "legend.fontsize": 9, "figure.constrained_layout.use": True,
    })


def save(fig, where, name):
    fig.savefig(where / f"task3_{name}.png", dpi=260, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def overview(d, dest):
    # 按日展示，保留日内波动范围；分区以目标时间为准。
    daily = d.grid[TARGET].resample("D").agg(["min", "max", "mean"])
    fig, ax = plt.subplots(figsize=(8.6, 2.55))
    borders = [d.times[0], d.times[d.train_end], d.times[d.valid_end], d.times[-1]]
    for i, (label, color) in enumerate(zip(["训练", "验证", "测试"], [BLUE, TEAL, RED])):
        left, right = borders[i:i+2]
        ax.axvspan(left, right, color=color, alpha=0.06)
        if i:
            ax.axvline(left, color=color, lw=1, ls="--")
        ax.text(left + pd.Timedelta(days=2), 0.92, label, transform=ax.get_xaxis_transform(),
                color=color, va="top", weight="bold")
    ax.fill_between(daily.index, daily["min"], daily["max"], color=BLUE, alpha=0.18, label="日内范围")
    ax.plot(daily.index, daily["mean"], lw=1.25, color=INK, label="日均浓度")
    ax.set_xlim(daily.index.min(), daily.index.max())
    ax.set_ylim(top=daily["max"].max()+18)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.set_ylabel("CO$_2$ 浓度（ppm）")
    ax.grid(axis="y")
    ax.legend(loc="upper center", ncol=2)
    save(fig, dest, "overview")


def correlation(d, dest):
    train = d.grid[d.grid.index < d.times[d.train_end]]
    matrix = train.corr()
    short = [s.split(" (")[0] for s in matrix.columns]
    fig, ax = plt.subplots(figsize=(8.1, 6.2))
    im = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(short)), short, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(short)), short, fontsize=8)
    ax.set_title("训练时段各气象指标的 Pearson 相关系数")
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.03)
    save(fig, dest, "correlation")


def comparison(table, dest):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.85), sharey=True)
    positions = np.arange(4)
    names = ["Persistence", "Ridge", "XGBoost", "GRU"]
    for ax, key in zip(axes, ["mae", "rmse"]):
        v = table.set_index("model")[key]
        for i, model in enumerate(names):
            pairs = [(model, 0, INK)] if i == 0 else [
                (model, -0.18, BLUE), (model + "-Delta", 0.18, TEAL)]
            for label, dy, color in pairs:
                ax.barh(i+dy, v[label], height=0.29, color=color)
                ax.text(v[label] + 0.025*v.max(), i+dy, f"{v[label]:.3f}", va="center", fontsize=9)
        ax.set_xlim(0, v.max()*1.27)
        ax.set_yticks(positions, names)
        ax.set_title(key.upper() + "（ppm）", fontsize=11)
        ax.grid(axis="x")
    axes[0].invert_yaxis()
    axes[1].legend(handles=[mpl.patches.Patch(color=BLUE, label="直接预测"),
                            mpl.patches.Patch(color=TEAL, label="预测变化量")],
                   loc="lower right", bbox_to_anchor=(1.04, 0.985), ncol=2, borderaxespad=0)
    save(fig, dest, "comparison")

def prediction(p, selected, dest):
    peak = p["Persistence_error"].abs().idxmax()
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 4.25))
    labels = ["测试集起始 72 小时", "最大单步变化附近的 6 小时"]
    for ax, frame, title, fmt in zip(
        axes, [p.iloc[:432], p.iloc[max(0,peak-18):peak+19]], labels, ["%m-%d %H:%M", "%H:%M"]
    ):
        ts = frame.timestamp
        ax.plot(ts, frame.actual, lw=1.45, color=INK, label="实测")
        ax.plot(ts, frame.Persistence, lw=1, color=RED, ls=":", label="持续性预测")
        ax.plot(ts, frame[selected], lw=1.2, color=TEAL, ls="--", label=selected)
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]) if "%m" in fmt else mdates.HourLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y")
        ax.set_ylabel("CO$_2$（ppm）")
        ax.set_xlim(ts.iloc[0], ts.iloc[-1])
        ax.tick_params(axis="x", labelsize=8)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=3, borderaxespad=0)
    moment = p.timestamp.iloc[peak]
    axes[1].axvline(moment, ls=":", color=RED, lw=1)
    axes[1].set_title(labels[1] + moment.strftime("  ·  %m-%d"), fontsize=11)
    save(fig, dest, "predictions")


def errors(p, selected, dest):
    err = p[selected+"_error"]
    rapid = p.Persistence_error.abs() >= 5
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.5, 2.55))
    extent = np.ceil(abs(err).max())
    ax.hist(err, bins=np.linspace(-extent, extent, 55), color=BLUE, log=True, rwidth=0.9)
    ax.axvline(0, color=INK, lw=1, ls="--")
    ax.set(xlabel="预测值 − 实测值（ppm）", ylabel="样本数（对数刻度）")
    ax.set_title(selected + " 的误差分布", fontsize=11)
    shares = [rapid.mean(), (err[rapid]**2).sum() / (err**2).sum()]
    for i, frac in enumerate(shares):
        bx.barh(i, 1-frac, color=TEAL, height=0.55)
        bx.barh(i, frac, left=1-frac, color=RED, height=0.55)
        bx.text(0.025, i, f"{1-frac:.1%}", va="center", color="white")
        bx.text(1.02, i, f"{frac:.1%}", va="center", color=RED, weight="bold")
    bx.set_yticks([0,1], ["样本数", "误差平方和"])
    bx.set_xticks([])
    bx.set_xlim(0,1.25)
    bx.invert_yaxis()
    bx.spines["bottom"].set_visible(False)
    bx.set_title("变化幅度 ≥ 5 ppm 的占比（橙色）", fontsize=11)
    save(fig, dest, "errors")


def learning(history, dest):
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 2.65))
    for ax, (name, frame) in zip(axes, history.groupby("model")):
        ax.plot(frame.epoch, frame.train_rmse, color=BLUE, label="训练")
        ax.plot(frame.epoch, frame.val_rmse, color=TEAL, label="验证")
        epoch = frame.loc[frame.val_rmse.idxmin(), "epoch"]
        ax.axvline(epoch, color=RED, ls=":", label=f"选中第 {epoch} 轮")
        ax.set(xlabel="训练轮次", ylabel="RMSE（ppm）")
        ax.set_title(name, fontsize=11)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True, nbins=6))
        ax.grid(axis="y")
        ax.legend(loc="lower right", bbox_to_anchor=(1.02, 1), ncol=3,
                  handlelength=1.1, columnspacing=0.7, borderaxespad=0)
    save(fig, dest, "learning")


def design(dest):
    fig, ax = plt.subplots(figsize=(8.5, 1.9))
    ax.set(xlim=(-1.25, 14.3), ylim=(-0.7, 2.9))
    ax.axis("off")
    for row in range(2):
        for j in range(13):
            left, bottom = row+j, 1.2-row
            color = BLUE if j < 12 else RED
            ax.add_patch(mpl.patches.Rectangle((left, bottom), 0.93, 0.8,
                                               facecolor=color, alpha=1 if j == 12 else 0.14))
            ax.text(left+0.46, bottom+0.4, "CO$_2$" if j == 12 else "21", ha="center",
                    va="center", color="white" if j == 12 else INK, fontsize=9)
        ax.text(-0.17, 1.6-row, f"样本 {row+1}", ha="right", va="center")
    for j in range(14):
        ax.text(j+0.46, 2.35, f"{(480+10*j)//60:02d}:{10*j%60:02d}", ha="center", fontsize=8)
    ax.text(0, -0.47, "蓝色格为每个时刻的 21 项观测，连续 12 格构成一个输入。", color=BLUE)
    ax.text(13.92, -0.47, "橙色格为预测目标。", ha="right", color=RED)
    save(fig, dest, "windows")

    fig, ax = plt.subplots(figsize=(8.6, 1.85))
    ax.set(xlim=(-0.78, 7.48), ylim=(-0.05, 1.7))
    ax.axis("off")
    centers = [0, 1.66, 3.32, 4.98, 6.64]
    for i, (center, title, subtitle) in enumerate(zip(
        centers, ["历史窗口", "单层 GRU", "全连接层", "线性输出", "下一时刻"],
        ["12 × 21", "末状态 64 维", "64 → 32", "32 → 1", "CO$_2$ 浓度"]
    )):
        color = BLUE if i < 3 else TEAL
        ax.add_patch(mpl.patches.Rectangle((center-0.66, 0.6), 1.32, 0.9,
                                           facecolor=color, alpha=0.10))
        ax.text(center, 1.21, title, color=color, weight="bold", ha="center")
        ax.text(center, 0.83, subtitle, ha="center", fontsize=9)
        if i:
            ax.annotate("", (center-0.67, 1.04), (center-0.98, 1.04),
                        arrowprops={"arrowstyle": "->", "color": INK, "shrinkA": 0, "shrinkB": 0})
    ax.text(3.32, 0.27, "ReLU 与 Dropout 0.1", ha="center", fontsize=9)
    ax.text(6.64, 0.27, "变化量加回末次实测", ha="center", fontsize=9)
    save(fig, dest, "gru")


def plot_all(data, out, dest):
    setup()
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    run = json.loads((out / "experiment.json").read_text(encoding="utf-8"))
    if run["source_sha256"] != data.audit["source_sha256"]:
        raise ValueError("原始数据与实验记录不符，请先重新训练")
    p = pd.read_csv(out / "predictions.csv", parse_dates=["timestamp"])
    design(dest)
    overview(data, dest)
    correlation(data, dest)
    comparison(pd.read_csv(out / "metrics.csv"), dest)
    prediction(p, run["selected"], dest)
    errors(p, run["selected"], dest)
    learning(pd.read_csv(out / "gru_history.csv"), dest)
