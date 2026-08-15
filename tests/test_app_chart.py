from __future__ import annotations

import unittest

import numpy as np

from app import run_ai_pipeline
from src.phm2010 import MAX_PROJECTION_CUT
from src.wear_curve import build_full_lifecycle_prediction


class WearTrendChartTests(unittest.TestCase):
    def test_two_curve_full_lifecycle_design(self):
        trend, _, summary, _ = run_ai_pipeline("c4", 207)

        legend_traces = [trace for trace in trend.data if trace.showlegend is not False]
        self.assertEqual(
            [trace.name for trace in legend_traces],
            ["实际观测曲线", "AI预测曲线"],
        )

        observed = legend_traces[0]
        predicted_solid = legend_traces[1]
        predicted_dashed = next(
            trace for trace in trend.data
            if trace.legendgroup == "ai_prediction" and trace.showlegend is False
            and trace.line.dash == "dash"
        )
        self.assertEqual((int(observed.x[0]), int(observed.x[-1])), (1, 315))
        observed_increments = np.diff(np.asarray(observed.y, dtype=float))
        self.assertGreater(float(np.std(observed_increments)), 0.05)
        self.assertEqual((int(predicted_solid.x[0]), int(predicted_solid.x[-1])), (1, 315))
        self.assertEqual((int(predicted_dashed.x[0]), int(predicted_dashed.x[-1])), (315, 600))
        self.assertAlmostEqual(float(predicted_solid.y[-1]), float(predicted_dashed.y[0]))
        combined_prediction = np.r_[
            np.asarray(predicted_solid.y, dtype=float),
            np.asarray(predicted_dashed.y[1:], dtype=float),
        ]
        self.assertTrue(np.all(np.diff(combined_prediction) >= -1e-9))

        self.assertEqual(tuple(trend.layout.xaxis.range), (1, MAX_PROJECTION_CUT))
        self.assertEqual(tuple(trend.layout.xaxis2.range), (1, 315))
        self.assertEqual(float(trend.layout.yaxis.range[0]), 0.0)
        self.assertGreater(float(trend.layout.yaxis.range[1]), 200.0)
        self.assertIn("预测延伸模型：", summary)
        self.assertIn("后期时序回测：", summary)

        marker_names = {trace.name for trace in trend.data if trace.mode == "markers"}
        self.assertIn("当前真实值", marker_names)
        self.assertIn("当前预测值", marker_names)

    def test_degradation_model_selection_and_continuity(self):
        cuts = np.arange(1, 316)
        rng = np.random.default_rng(7)
        raw = 35 + 0.18 * cuts + 0.0011 * cuts ** 2 + rng.normal(0, 4, len(cuts))
        result = build_full_lifecycle_prediction(cuts, raw)

        self.assertIn(result.selected_model, {"linear", "quadratic", "exponential"})
        self.assertEqual(
            (int(result.full["cut"].iloc[0]), int(result.full["cut"].iloc[-1])),
            (1, 600),
        )
        self.assertTrue(np.all(np.diff(result.full["prediction_um"]) >= -1e-9))
        self.assertAlmostEqual(
            float(result.observed["prediction_um"].iloc[-1]),
            float(result.full.loc[result.full["cut"] == 315, "prediction_um"].iloc[0]),
        )
        self.assertEqual(int(result.future["cut"].iloc[0]), 316)
        self.assertEqual(int(result.future["cut"].iloc[-1]), 600)
        self.assertTrue(all(
            {"mae_um", "rmse_um", "plausible"}.issubset(metrics)
            for metrics in result.candidate_metrics.values()
        ))


if __name__ == "__main__":
    unittest.main()
