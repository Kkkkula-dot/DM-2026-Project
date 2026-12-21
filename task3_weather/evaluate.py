"""同一组预测目标上的配对评估。误差统一定义为预测减实测。"""
import numpy as np
import pandas as pd


def metrics(y, pred):
    error = pred - y
    sse = error @ error
    sst = np.sum((y - y.mean()) ** 2)
    return {"mae": np.abs(error).mean(), "rmse": np.sqrt(sse / len(y)),
            "r2": 1 - sse / sst if sst else np.nan, "bias": error.mean()}


def evaluate(data, preds, out):
    a, b = data.train_end, data.valid_end
    cut = b - a
    valid = {k: metrics(data.y[a:b], p[:cut]) for k, p in preds.items()}
    chosen = min(valid, key=lambda k: valid[k]["rmse"])
    y = data.y[b:]
    details = pd.DataFrame({"timestamp": data.times[b:], "actual": y})
    rows, slices = [], []
    # 仅用于事后诊断。真实变化量不作为模型输入。
    rapid = np.abs(y - data.last[b:]) >= 5
    for name, pred in preds.items():
        p = pred[cut:]
        if p.shape != y.shape or not np.isfinite(pred).all():
            raise ValueError(f"{name} 预测长度错误或存在无效数值")
        details[name] = p
        details[name + "_error"] = p - y
        scores = metrics(y, p)
        rows.append(dict(model=name, validation_rmse=valid[name]["rmse"], **scores))
        for label, mask in (("below_5ppm", ~rapid), ("at_least_5ppm", rapid)):
            if mask.any():
                errors = p[mask] - y[mask]
                slices.append(dict(model=name, group=label, count=int(mask.sum()),
                                   mae=np.abs(errors).mean(), rmse=np.sqrt(np.mean(errors**2)),
                                   sse_share=np.sum(errors**2) / np.sum((p-y)**2)))
    # 记录训练浓度范围外的误差，检查直接预测是否受到外推限制。
    lo, hi = data.y[:a].min(), data.y[:a].max()
    outside = (y < lo) | (y > hi)
    ranges = []
    for name in preds:
        p = details[name].to_numpy()
        errors = np.abs(p - y)
        ranges.append(dict(model=name, train_min=lo, train_max=hi, test_min=y.min(),
                           test_max=y.max(), prediction_min=p.min(), prediction_max=p.max(),
                           outside_count=outside.sum(),
                           outside_mae=errors[outside].mean() if outside.any() else np.nan,
                           inside_mae=errors[~outside].mean() if (~outside).any() else np.nan))
    pd.DataFrame(ranges).to_csv(out / "range_check.csv", index=False, float_format="%.9f")
    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False, float_format="%.9f")
    details.to_csv(out / "predictions.csv", index=False, float_format="%.9f")
    pd.DataFrame(slices).to_csv(out / "change_groups.csv", index=False, float_format="%.9f")
    print(table.round(5).to_string(index=False))
    return chosen
