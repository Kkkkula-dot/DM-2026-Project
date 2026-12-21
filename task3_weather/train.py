"""以验证集 RMSE 选择模型参数。训练函数不接收测试标签。"""
from copy import deepcopy

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn
from xgboost import XGBRegressor

SEED = 2026


def rmse(diff):
    return float(np.sqrt(np.mean(np.square(diff))))


class ForecastGRU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.GRU(width, 64, batch_first=True)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 1))

    def forward(self, inputs):
        _, state = self.encoder(inputs)
        return self.head(state[-1]).squeeze(-1)


def fit_gru(x, target, a, name, history):
    # target 截止于验证集末。归一化后的损失便于两种目标使用相同学习率。
    torch.manual_seed(SEED)
    z = torch.as_tensor(x, dtype=torch.float32)
    mean, sd = float(target[:a].mean()), float(target[:a].std())
    t = torch.as_tensor((target - mean) / sd, dtype=torch.float32)
    net = ForecastGRU(x.shape[2])
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    best, best_epoch = np.inf, 0
    b = len(target)
    for epoch in range(1, 51):
        net.train()
        for ids in torch.randperm(a).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(net(z[ids]), t[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(batch) for batch in z[:b].split(512)]).numpy() * sd + mean
        err = pred - target
        val = rmse(err[a:])
        history.append(dict(model=name, epoch=epoch, train_rmse=rmse(err[:a]), val_rmse=val))
        if val < best:
            best, best_epoch, state = val, epoch, deepcopy(net.state_dict())
        if epoch - best_epoch >= 7:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        predictions = torch.cat([net(batch) for batch in z[a:].split(512)]).numpy()
    return predictions.astype(float) * sd + mean, {"epoch": best_epoch}


def fit_models(x, last, target, a):
    """x 和 last 包含测试输入，target 仅含训练及验证真值，a 为训练集长度。"""
    torch.set_num_threads(1)
    b = len(target)
    flat = x.reshape(len(x), -1)
    preds = {"Persistence": last[a:]}
    params = {"Persistence": {}}
    history, search = [], []
    for residual in (False, True):
        suffix = "-Delta" if residual else ""
        offset = last if residual else np.zeros_like(last)
        t = target - offset[:b]
        for family in ("Ridge", "XGBoost"):
            name = family + suffix
            candidates = []
            if family == "Ridge":
                for alpha in (0.1, 1, 10, 100, 1000, 10000):
                    model = Ridge(alpha=alpha, solver="cholesky").fit(flat[:a], t[:a])
                    candidates.append((model, {"alpha": alpha}))
            else:
                for depth in (3, 5):
                    model = XGBRegressor(
                        n_estimators=400, learning_rate=0.05, max_depth=depth,
                        tree_method="hist", objective="reg:squarederror", eval_metric="rmse",
                        early_stopping_rounds=25, random_state=SEED, n_jobs=4,
                    )
                    model.fit(flat[:a], t[:a], eval_set=[(flat[a:b], t[a:])], verbose=False)
                    candidates.append((model, {"depth": depth, "trees": model.best_iteration + 1}))
            scores = []
            for model, config in candidates:
                score = rmse(model.predict(flat[a:b]) - t[a:])
                search.append(dict(model=name, validation_rmse=score, **config))
                scores.append(score)
            chosen, params[name] = candidates[int(np.argmin(scores))]
            preds[name] = chosen.predict(flat[a:]) + offset[a:]
            print(name, params[name], "validation RMSE", min(scores), flush=True)

        name = "GRU" + suffix
        yhat, params[name] = fit_gru(x, t, a, name, history)
        preds[name] = yhat + offset[a:]
        print(name, params[name], "validation RMSE", rmse(yhat[:b-a] - t[a:]), flush=True)
    return preds, params, history, search
