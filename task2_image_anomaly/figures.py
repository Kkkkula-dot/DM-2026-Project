"""Rebuild report figures directly from saved predictions and the original images."""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image
from pathlib import Path

from detect import ROOT, CATEGORIES, data_root

INK, TEAL, RED = "#172c42", "#087e83", "#c24928"
FONT = "Times New Roman" if any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist) else "DejaVu Serif"
plt.rcParams.update({"font.family": FONT, "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK, "axes.edgecolor": "#afbdca",
                     "xtick.color": INK, "ytick.color": INK, "axes.titleweight": "bold"})


def distribution(groups, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.15))
    for ax, (category, rows) in zip(axes, groups.items()):
        threshold = float(rows[0]["local_threshold"])
        ax.set_title(f"{category.title()}  (n = {len(rows)})", loc="left", pad=10)
        ax.axvline(threshold, ls="--", c=INK, lw=1.1)
        rng = np.random.default_rng(2026)
        for y, color, marker in [(0, TEAL, "o"), (1, RED, "^")]:
            scores = [float(r["local_score"]) for r in rows if int(r["label"]) == y]
            ax.scatter(scores, y + rng.uniform(-.205, .205, len(scores)), s=38,
                       marker=marker, c=color, edgecolor="white", linewidth=.55)
        ax.set(ylim=(-.5, 1.5), yticks=[0, 1], yticklabels=["Normal", "Defect"],
               xlabel="Local anomaly score")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e4eaee")
        ax.text(threshold, .50, f"  {threshold:.4f}  ", va="center", ha="center",
                backgroundcolor="white", fontsize=10)
    fig.legend([Line2D([0], [0], color=INK, ls="--", lw=1.1)],
               ["Threshold selected on training data"], loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, .095, 1, 1))
    fig.savefig(out / "task2_scores.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def examples(folder, groups, maps, out):
    fig, axes = plt.subplots(4, 4, figsize=(9, 9.45))
    fig.subplots_adjust(left=.07, right=.99, bottom=.085, top=.965, hspace=.24, wspace=.06)
    for block, (category, rows) in enumerate(groups.items()):
        i = 2 * block
        norm = Normalize(0, 1.4)
        threshold = float(rows[0]["local_threshold"])
        scores = np.array([float(r["local_score"]) for r in rows])
        labels = np.array([int(r["label"]) for r in rows])
        normal, bad = [np.flatnonzero(labels == label) for label in (0, 1)]
        selection = [normal[scores[normal].argmin()], bad[scores[bad].argmax()],
                     normal[scores[normal].argmax()], bad[scores[bad].argmin()]]
        for j, k in enumerate(selection):
            row = rows[k]
            result = {(0, 0): "TN", (1, 1): "TP", (0, 1): "FP", (1, 0): "FN"}[
                labels[k], int(row["local_pred"])]
            with Image.open(folder / row["path"]) as im:
                image = np.asarray(im.convert("RGB").resize((512, 512)))
            a, b = axes[i, j], axes[i + 1, j]
            a.imshow(image)
            a.set_title(f"{Path(row['filename']).stem}   {result}   {scores[k]:.3f}",
                        color=RED if result in ("FP", "FN") else INK, pad=4)
            b.imshow(image, extent=(0, 1, 0, 1))
            overlay = b.imshow(maps[category][k] / threshold, cmap="inferno", norm=norm,
                               extent=(0, 1, 0, 1), interpolation="bilinear", alpha=.65)
            for ax in (a, b):
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines[:].set_visible(False)
        axes[i, 0].set_ylabel(category.title(), fontweight="bold", fontsize=13)
        axes[i + 1, 0].set_ylabel("Distance map")
    bar = fig.colorbar(overlay, cax=fig.add_axes([.25, .044, .56, .013]), orientation="horizontal",
                       ticks=[0, .25, .50, .75, 1, 1.25, 1.4])
    bar.set_label("Patch distance / category threshold  (clipped at 1.4)")
    fig.savefig(out / "task2_cases.png", dpi=280, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--results", type=Path, default=ROOT / "results/task2")
    parser.add_argument("--output", type=Path, default=ROOT / "report/figures")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.results / "predictions.csv").open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    groups = {c: [r for r in records if r["category"] == c] for c in CATEGORIES}
    distribution(groups, args.output)
    with np.load(args.results / "heatmaps.npz") as maps:
        examples(data_root(args.data), groups, maps, args.output)
