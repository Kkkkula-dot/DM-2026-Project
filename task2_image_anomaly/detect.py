"""Image-level defect detection with a frozen feature extractor and two memory banks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
import torch
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = {"hazelnut": 55, "zipper": 47}
SEED = 2026
TRANSFORM = Compose([Resize((320, 320)), ToTensor(),
                     Normalize([.485, .456, .406], [.229, .224, .225])])


def data_root(path=None):
    candidates = [path] if path else [ROOT / "data", ROOT.parent / "DM_2026_Dataset"]
    for parent in candidates:
        for depth in range(3):
            folder = parent.joinpath(*(["Image_Anomaly_Detection"] * depth))
            if (folder / "hazelnut/train/good").is_dir():
                return folder
    raise FileNotFoundError("Specify --data with extracted hazelnut/ and zipper/ folders.")


def split_files(folder, n_test):
    groups = [sorted((folder / part).glob("*.png"))
              for part in ("train/good", "train/bad", "test")]
    sizes = [len(group) for group in groups]
    if sizes != [200, 50, n_test]:
        raise ValueError(f"{folder}: expected 200/50/{n_test} PNG files, got {sizes}")
    good, bad, test = groups
    np.random.default_rng(SEED).shuffle(good)
    return good[:150], good[150:] + bad, test


def features(paths, net, device):
    for start in range(0, len(paths), 8):
        batch = []
        for path in paths[start:start + 8]:
            with Image.open(path) as im:
                batch.append(TRANSFORM(im.convert("RGB")))
        x = torch.stack(batch).to(device)
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        low = net.layer2(net.layer1(x))
        high = net.layer3(low)
        low = F.avg_pool2d(low, 3, 1, 1, count_include_pad=False)
        high = F.avg_pool2d(high, 3, 1, 1, count_include_pad=False)
        high = F.interpolate(high, low.shape[-2:], mode="bilinear", align_corners=False)
        # Equal contribution from the two layers. Use the same features for both methods.
        x = torch.cat([F.normalize(low), F.normalize(high)], dim=1)
        patches = F.normalize(x.flatten(2).transpose(1, 2), dim=-1)
        yield patches, F.normalize(x.mean((2, 3)))


def build_bank(paths, net, device):
    rng = np.random.default_rng(SEED)
    local, global_ = [], []
    for patches, pooled in features(paths, net, device):
        for image in patches:
            indices = rng.choice(len(image), size=128, replace=False)
            local.append(image[indices])
        global_.append(pooled)
    return torch.cat(local).T.contiguous(), torch.cat(global_).T.contiguous()


def distance(query, bank):
    # Squared L2 on unit vectors is 2 - 2*cosine. Bound temporary memory per chunk.
    return torch.cat([(2 - 2 * (chunk @ bank).amax(1)).clamp_min(0).sqrt()
                      for chunk in query.split(1024)])


def score(paths, net, device, banks):
    local, global_ = banks
    maps, baseline = [], []
    for patches, pooled in features(paths, net, device):
        maps.append(distance(patches.flatten(0, 1), local).view(-1, 40, 40).cpu())
        baseline.append(distance(pooled, global_).cpu())
    maps = torch.cat(maps)
    scores = maps.flatten(1).topk(5).values.mean(1)
    return {"local": scores.numpy(), "global": torch.cat(baseline).numpy()}, maps.numpy()


def calibrate(scores, labels):
    """Maximize balanced validation accuracy, preferring fewer false positives on ties."""
    unique = np.unique(np.asarray(scores, dtype=float))
    cuts = np.r_[unique[0], (unique[1:] + unique[:-1]) / 2, np.nextafter(unique[-1], np.inf)]
    predictions = scores[None, :] >= cuts[:, None]
    positives = predictions[:, labels == 1].sum(1)
    negatives = predictions[:, labels == 0].sum(1)
    objective = positives * (labels == 0).sum() - negatives * (labels == 1).sum()
    return cuts[np.flatnonzero(objective == objective.max())[-1]]


def evaluate(labels, scores, threshold):
    tn, fp, fn, tp = confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel()
    return dict(threshold=threshold, auroc=roc_auc_score(labels, scores),
                ap=average_precision_score(labels, scores),
                precision=tp / max(tp + fp, 1), recall=tp / (tp + fn),
                f1=2 * tp / (2 * tp + fp + fn), tp=tp, fp=fp, fn=fn, tn=tn)


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(folder, output, device):
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.manual_seed(SEED)
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).to(device).eval()
    output.mkdir(parents=True, exist_ok=True)
    records, metrics, splits, heatmaps = [], [], [], {}
    for category, size in CATEGORIES.items():
        train, val, test = split_files(folder / category, size)
        for part, paths in [("memory", train), ("calibration", val)]:
            splits.extend(dict(path=p.relative_to(folder).as_posix(), split=part) for p in paths)
        print(category, "building normal memory", flush=True)
        banks = build_bank(train, net, device)
        val_y = np.array([int(p.parent.name == "bad") for p in val])
        print(category, "calibrating", flush=True)
        val_scores, _ = score(val, net, device, banks)
        cuts = {m: calibrate(s.astype(float), val_y) for m, s in val_scores.items()}
        print(category, "scoring test images", cuts, flush=True)
        test_scores, heatmaps[category] = score(test, net, device, banks)
        for part, paths, values in [("calibration", val, val_scores), ("test", test, test_scores)]:
            for i, path in enumerate(paths):
                row = dict(category=category, filename=path.name,
                           path=path.relative_to(folder).as_posix(), split=part,
                           label=int(val_y[i]) if part == "calibration" else None)
                for method, scores in values.items():
                    value = float(scores[i])
                    row[f"{method}_score"] = value
                    row[f"{method}_threshold"] = cuts[method]
                    row[f"{method}_pred"] = int(value >= cuts[method])
                records.append(row)
        del banks

    # First access to test labels occurs after both categories' predictions are frozen.
    labels = json.loads((folder / "image_anomaly_labels.json").read_text(encoding="utf-8-sig"))
    for row in records:
        if row["split"] == "test":
            row["label"] = {"good": 0, "bad": 1}[labels[row["path"]]["label"]]
    for split in ("calibration", "test"):
        subset = [r for r in records if r["split"] == split]
        save_csv(output / ("predictions.csv" if split == "test" else "calibration.csv"), subset)
        for category in CATEGORIES:
            group = [r for r in subset if r["category"] == category]
            for method in ("local", "global"):
                values = evaluate(np.array([r["label"] for r in group]),
                                  np.array([r[f"{method}_score"] for r in group]),
                                  group[0][f"{method}_threshold"])
                metrics.append(dict(split=split, category=category, method=method, **values))
    save_csv(output / "metrics.csv", metrics)
    save_csv(output / "train_split.csv", splits)
    np.savez_compressed(output / "heatmaps.npz", **heatmaps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/task2")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    run(data_root(args.data), args.output, args.device)
    print("Saved", args.output)
