"""运行完整实验，也可用已保存的预测独立重绘图表。"""
import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from preprocess import ROOT, prepare
from evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/weather.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results/task3")
    parser.add_argument("--figures", type=Path, default=ROOT / "report/figures")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--plots-only", action="store_true")
    flags.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    data = prepare(args.data)
    if not args.plots_only:
        from train import fit_models, SEED
        with threadpool_limits(limits=1, user_api="blas"):
            forecasts, params, history, trials = fit_models(
                data.standardize(), data.last, data.y[:data.valid_end], data.train_end
            )
        chosen = evaluate(data, forecasts, out)
        print("Selected by validation RMSE:", chosen)
        audit = dict(data.audit, seed=SEED, parameters=params, selected=chosen)
        (out / "experiment.json").write_text(
            json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for filename, records in (("gru_history", history), ("search", trials)):
            pd.DataFrame(records).to_csv(out / f"{filename}.csv", index=False, float_format="%.9f")
    if not args.no_plots:
        from visualization import plot_all
        plot_all(data, out, args.figures)


if __name__ == "__main__":
    main()
