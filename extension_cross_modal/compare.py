"""Verify per-sample predictions and regenerate precision-recall plots."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve

root = Path(__file__).resolve().parents[1]
out = root / "results/extension"
df = pd.read_csv(out/"predictions.csv")
scores = pd.read_csv(out/"metrics.csv").set_index(["dataset","model"])
fig, axes = plt.subplots(1, 3, figsize=(9, 3), layout="constrained", sharey=True)
for ax, (cat, n, positives) in zip(axes, [("hazelnut",55,15), ("zipper",47,15), ("thyroid",1933,94)]):
    part = df[df.dataset == cat]
    assert len(part) == 2*n and part.groupby("sample").label.nunique().max() == 1
    for model, color in [("KNN","#00695C"),("IF","#C35222")]:
        d = part[part.model == model]
        assert d["sample"].nunique() == n and d.label.sum() == positives
        np.testing.assert_array_equal(d.score > d.threshold, d.prediction)
        row = scores.loc[cat, model]
        ap = average_precision_score(d.label,d.score)
        np.testing.assert_allclose([ap,roc_auc_score(d.label,d.score)], [row.ap,row.auc])
        p,r,_ = precision_recall_curve(d.label,d.score)
        ax.step(r,p,where="post",label=f"{model}  AP {ap:.3f}",color=color,lw=1.6)
    ax.axhline(positives/n,color="#768598",ls=":",label=f"Prior  {positives/n:.3f}")
    ax.set(title=cat.title(), xlabel="Recall",xlim=(-.02,1.02),ylim=(-.03,1.05))
    ax.legend(fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.22),frameon=False)
    ax.grid(alpha=.18)
axes[0].set_ylabel("Precision")
fig.savefig(root/"report/figures/extension_pr.png",dpi=200)
print("Checked",len(df),"predictions")
