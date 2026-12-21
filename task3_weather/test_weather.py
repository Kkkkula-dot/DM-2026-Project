"""从项目根目录运行 python -m unittest discover -s task3_weather。"""
import json
import unittest

import numpy as np
import pandas as pd

from evaluate import metrics
from preprocess import ROOT, TARGET, prepare, make_windows


class WindowTests(unittest.TestCase):
    def test_input_precedes_target(self):
        grid = pd.DataFrame({"a": np.arange(15), TARGET: np.arange(15) + 50},
                            index=pd.date_range("2020-01-01", periods=15, freq="10min"))
        times, x, y = make_windows(grid)
        np.testing.assert_array_equal(y, [62, 63, 64])
        np.testing.assert_array_equal(x[0], grid.iloc[:12].to_numpy())
        self.assertEqual(times[0], grid.index[12])
        # 若其他指标在目标时刻缺失，只应影响随后的输入窗口。
        grid.iloc[12, 0] = np.nan
        times, _, _ = make_windows(grid)
        self.assertEqual(list(times), [grid.index[12]])
        grid.iloc[12, 1] = np.nan
        self.assertEqual(len(make_windows(grid)[0]), 0)

    def test_metrics(self):
        actual = np.array([1., 3.])
        pred = np.array([2., 2.])
        self.assertEqual(metrics(actual, pred), dict(mae=1., rmse=1., r2=0., bias=0.))


class CourseResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = prepare(ROOT / "data/weather.csv")
        cls.out = ROOT / "results/task3"
        cls.experiment = json.loads((cls.out / "experiment.json").read_text(encoding="utf-8"))
        cls.table = pd.read_csv(cls.out / "metrics.csv").set_index("model")
        cls.p = pd.read_csv(cls.out / "predictions.csv", parse_dates=["timestamp"])

    def test_time_split_and_mask(self):
        d = self.data
        self.assertEqual(d.audit["source_sha256"], self.experiment["source_sha256"])
        self.assertEqual((d.train_end, d.valid_end, len(d.y)), (18237, 22145, 26053))
        self.assertEqual(d.x.shape, (26053, 12, 21))
        self.assertTrue(d.times.is_monotonic_increasing and d.times.is_unique)
        self.assertTrue(np.isfinite(d.x).all())
        for j in range(12):
            raw = d.grid.loc[d.times - pd.Timedelta(minutes=10*(12-j))].to_numpy()
            np.testing.assert_array_equal(d.x[:, j], raw)
        np.testing.assert_array_equal(d.y, d.grid.loc[d.times, TARGET].to_numpy())

    def test_scaler_uses_training_only(self):
        d = self.data
        z = d.standardize()
        np.testing.assert_allclose(z[:d.train_end].mean(0), 0, atol=1e-10)
        np.testing.assert_allclose(z[:d.train_end].std(0), 1, atol=1e-10)
        old = d.x[-1].copy()
        try:
            d.x[-1] += 1e5
            np.testing.assert_array_equal(z[:-1], d.standardize()[:-1])
        finally:
            d.x[-1] = old

    def test_every_prediction_and_metric(self):
        d, p = self.data, self.p
        self.assertEqual(self.experiment["selected"], self.table.validation_rmse.idxmin())
        self.assertEqual(len(self.table), 7)
        np.testing.assert_array_equal(p.timestamp, d.times[d.valid_end:].to_numpy())
        np.testing.assert_allclose(p.actual, d.y[d.valid_end:])
        np.testing.assert_allclose(p.Persistence, d.last[d.valid_end:])
        for name, row in self.table.iterrows():
            diff = (p[name] - p.actual).to_numpy()
            np.testing.assert_allclose(diff, p[name + "_error"], atol=2e-9)
            self.assertAlmostEqual(np.mean(abs(diff)), row.mae, places=7)
            self.assertAlmostEqual(np.sqrt(np.mean(diff**2)), row.rmse, places=7)
            self.assertAlmostEqual(1-np.mean(diff**2)/p.actual.var(ddof=0), row.r2, places=7)

    def test_diagnostics(self):
        groups = pd.read_csv(self.out / "change_groups.csv")
        for _, rows in groups.groupby("model"):
            self.assertEqual(rows["count"].sum(), len(self.p))
            self.assertAlmostEqual(rows.sse_share.sum(), 1, places=7)
