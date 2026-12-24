"""One-class comparison on industrial images and structured measurements."""
import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]


def features(blob):
    with Image.open(io.BytesIO(blob)) as image:
        rgb = np.asarray(image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)) / 255.
    dy, dx = np.gradient(rgb.mean(2))
    blocks = np.dstack([rgb, abs(dx), abs(dy)]).reshape(8, 16, 8, 16, 5)
    return np.concatenate([blocks.mean((1, 3)), blocks.std((1, 3))], axis=2).ravel()


def datasets(folder):
    with ZipFile(folder / "Image_Anomaly_Detection.zip") as z:
        root = "Image_Anomaly_Detection/"
        labels = json.loads(z.read(root + "image_anomaly_labels.json"))
        for cat in ("hazelnut", "zipper"):
            train = sorted(k for k in z.namelist() if k.startswith(root+cat+"/train/good/") and k.endswith(".png"))
            test = sorted(k for k in labels if k.startswith(cat+"/test/"))
            y = np.array([int(labels[k]["label"] == "bad") for k in test])
            with ThreadPoolExecutor(4) as pool:
                x = np.stack(list(pool.map(lambda k: features(z.read(k)), train+[root+k for k in test])))
            yield cat, x[:len(train)], x[len(train):], y, test
    with ZipFile(folder / "thyroid.zip") as z:
        train = pd.read_csv(z.open("thyroid/train-set.csv"))
        test = pd.read_csv(z.open("thyroid/test-set.csv"))
        yield "thyroid", train.to_numpy(), test[train.columns].to_numpy(), test.label.to_numpy(int), test.index


def detect(normal, test):
    fit, cal = train_test_split(normal, test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(fit)
    library = scaler.transform(fit)
    query = scaler.transform(np.vstack([cal, test]))
    knn = NearestNeighbors(n_neighbors=5, algorithm="brute").fit(library)
    forest = IsolationForest(n_estimators=300, random_state=42).fit(library)
    for name, values in (("KNN", knn.kneighbors(query)[0].mean(1)),
                         ("IF", -forest.score_samples(query))):
        scores = values[len(cal):]
        threshold = np.quantile(values[:len(cal)], .95)
        yield name, scores, threshold, len(fit), len(cal)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT/"data")
    args = parser.parse_args()
    out = ROOT/"results/extension"
    out.mkdir(parents=True, exist_ok=True)
    rows, records = [], []
    for cat, normal, test, y, ids in datasets(args.data):
        for model, s, threshold, n, m in detect(normal, test):
            pred = (s > threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
            p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
            rows.append(dict(dataset=cat, model=model, fit=n, calibration=m,
                             auc=roc_auc_score(y, s), ap=average_precision_score(y, s),
                             precision=p, recall=r, f1=f, tn=tn, fp=fp, fn=fn, tp=tp))
            records.append(pd.DataFrame(dict(dataset=cat, model=model, sample=ids,
                                             score=s, threshold=threshold, prediction=pred, label=y)))
    result = pd.DataFrame(rows)
    result.to_csv(out/"metrics.csv", index=False)
    pd.concat(records).to_csv(out/"predictions.csv", index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
