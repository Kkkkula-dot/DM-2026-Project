"""Verify saved split, thresholds, scores, labels and metrics without running inference."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from detect import CATEGORIES, ROOT, calibrate, data_root, evaluate, split_files


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def verify(folder, results):
    labels = json.loads((folder / "image_anomaly_labels.json").read_text(encoding="utf-8-sig"))
    split = read(results / "train_split.csv")
    cal = read(results / "calibration.csv")
    test = read(results / "predictions.csv")
    metrics = read(results / "metrics.csv")
    assert len(split) == 500 and len(cal) == 200 and len(test) == 102 and len(metrics) == 8
    with np.load(results / "heatmaps.npz") as maps:
        for name, count in CATEGORIES.items():
            memory, val, files = split_files(folder / name, count)
            for part, paths in [("memory", memory), ("calibration", val)]:
                saved = [r["path"] for r in split if r["split"] == part and r["path"].startswith(name + "/")]
                assert saved == [p.relative_to(folder).as_posix() for p in paths]
            assert set(memory).isdisjoint(val)
            assert maps[name].shape == (count, 40, 40)
            assert np.isfinite(maps[name]).all()
            top5 = np.sort(maps[name].reshape(count, -1))[:, -5:].mean(1)
            for method in ("local", "global"):
                for part, table, paths in [("calibration", cal, val), ("test", test, files)]:
                    rows = [r for r in table if r["category"] == name]
                    assert [folder / r["path"] for r in rows] == paths
                    assert all(r["split"] == part and Path(r["path"]).name == r["filename"] for r in rows)
                    y = np.array([int(r["label"]) for r in rows])
                    s = np.array([float(r[method + "_score"]) for r in rows])
                    assert np.isfinite(s).all()
                    if part == "calibration":
                        assert y.tolist() == [int(p.parent.name == "bad") for p in paths]
                        cut = calibrate(s, y)
                    else:
                        assert y.tolist() == [int(labels[r["path"]]["label"] == "bad") for r in rows]
                        if method == "local":
                            np.testing.assert_allclose(s, top5, atol=1e-6)
                    assert all(float(r[method + "_threshold"]) == cut for r in rows)
                    assert (s >= cut).tolist() == [int(r[method + "_pred"]) for r in rows]
                    saved, = [r for r in metrics if (r["split"], r["method"], r["category"]) == (part, method, name)]
                    for key, value in evaluate(y, s, cut).items():
                        np.testing.assert_allclose(float(saved[key]), value, atol=1e-10, rtol=0)
            print(f"{name}: {count} predictions verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--results", type=Path, default=ROOT / "results/task2")
    args = parser.parse_args()
    verify(data_root(args.data), args.results)
