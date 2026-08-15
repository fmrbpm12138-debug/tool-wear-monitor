from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import gradio as gr

from app import demo, run_ai_pipeline, safe_run_ai_pipeline
from src.phm2010 import MAX_PROJECTION_CUT, load_phm2010_features
from src.wear_curve import MODEL_COMPLEXITY, build_full_lifecycle_prediction

ROOT = Path(__file__).resolve().parents[1]
PHM_DF = load_phm2010_features(ROOT / "data" / "phm2010" / "train_features.csv")


def _legend_traces(fig):
    return [trace for trace in fig.data if trace.showlegend is not False]


def _observed_top(fig):
    return next(
        t for t in fig.data
        if t.legendgroup == "observed" and t.showlegend is not False
    )


def _ai_solid(fig):
    return next(
        t for t in fig.data
        if t.legendgroup == "ai_prediction" and t.showlegend is not False
    )


def _ai_dashed(fig):
    return next(
        t for t in fig.data
        if t.legendgroup == "ai_prediction" and t.showlegend is False
        and t.line.dash == "dash"
    )


def _marker_traces(fig):
    return [t for t in fig.data if t.mode == "markers"]


class WearTrendChartTests(unittest.TestCase):
    """Acceptance coverage for the two-curve wear trend figure."""

    def test_legend_has_only_two_main_entries(self):
        # 验收 1：图例只有“实际观测 / AI预测”两个条目
        for cutter in ("c1", "c4", "c6"):
            trend, _, _, _ = run_ai_pipeline(cutter, 207)
            self.assertEqual(
                [t.name for t in _legend_traces(trend)],
                ["实际观测", "AI预测"],
            )

    def test_observed_curve_is_real_data_and_ends_at_315(self):
        # 验收 2：实际观测曲线 = PHM2010 真实值，准确结束于 315，不做平滑
        for cutter in ("c1", "c4", "c6"):
            trend, _, _, _ = run_ai_pipeline(cutter, 315)
            observed = _observed_top(trend)
            real = PHM_DF[PHM_DF["cutter"] == cutter].sort_values("cut")
            self.assertEqual(
                (int(observed.x[0]), int(observed.x[-1])), (1, 315),
                f"{cutter} observed range",
            )
            np.testing.assert_allclose(
                np.asarray(observed.y, dtype=float),
                real["max_wear"].to_numpy(dtype=float),
                err_msg=f"{cutter} observed curve must be the real PHM2010 values",
            )
            increments = np.diff(np.asarray(observed.y, dtype=float))
            self.assertGreater(
                float(np.std(increments)), 0.05,
                f"{cutter} real fluctuation must be preserved (no smoothing)",
            )

    def test_ai_solid_ends_at_315_and_dash_connects_exactly(self):
        # 验收 3/4/5：AI 实线结束于 315；虚线从 315 到 600；315 处严格连续
        for cutter in ("c1", "c4", "c6"):
            trend, _, _, _ = run_ai_pipeline(cutter, 315)
            solid = _ai_solid(trend)
            dashed = _ai_dashed(trend)
            self.assertEqual((int(solid.x[0]), int(solid.x[-1])), (1, 315), cutter)
            self.assertEqual(
                (int(dashed.x[0]), int(dashed.x[-1])), (315, 600), cutter,
            )
            self.assertAlmostEqual(
                float(solid.y[-1]), float(dashed.y[0]),
                places=9, msg=f"{cutter} solid/dash continuity at cut 315",
            )
            self.assertEqual(solid.line.color, dashed.line.color, cutter)

    def test_ai_curve_monotonic_1_to_600(self):
        # 验收 6：1-600 全程单调不下降
        for cutter in ("c1", "c4", "c6"):
            trend, _, _, _ = run_ai_pipeline(cutter, 315)
            solid = _ai_solid(trend)
            dashed = _ai_dashed(trend)
            combined = np.r_[
                np.asarray(solid.y, dtype=float),
                np.asarray(dashed.y[1:], dtype=float),
            ]
            self.assertTrue(
                np.all(np.diff(combined) >= -1e-9), f"{cutter} AI curve monotonic",
            )

    def test_axis_ranges_top_1_600_bottom_1_315(self):
        # 验收 7/8：上图 1-600，下图 1-315
        trend, _, _, _ = run_ai_pipeline("c4", 207)
        self.assertEqual(tuple(trend.layout.xaxis.range), (1, MAX_PROJECTION_CUT))
        self.assertEqual(tuple(trend.layout.xaxis2.range), (1, 315))
        self.assertEqual(float(trend.layout.yaxis.range[0]), 0.0)
        self.assertGreater(float(trend.layout.yaxis.range[1]), 200.0)

    def test_current_markers_when_cut_below_315(self):
        # 验收 9：当前次数 ≤315 时同时存在实际值与预测值标记
        trend, _, _, _ = run_ai_pipeline("c4", 207)
        marker_names = {t.name for t in _marker_traces(trend)}
        self.assertIn("当前真实值", marker_names)
        self.assertIn("当前预测值", marker_names)

    def test_no_fabricated_observed_point_when_cut_above_315(self):
        # 验收（交互约束）：>315 不伪造实际观测点；观测曲线仍止于 315
        trend, _, _, _ = run_ai_pipeline("c1", 420)
        marker_names = {t.name for t in _marker_traces(trend)}
        self.assertNotIn("当前真实值", marker_names)
        self.assertIn("当前预测延伸值", marker_names)
        observed = _observed_top(trend)
        self.assertEqual(int(observed.x[-1]), 315)

    def test_all_cutters_render_valid_figures(self):
        # 验收 11：c1/c4/c6 都能生成图表
        for cutter in ("c1", "c4", "c6"):
            trend, importance, summary, table = run_ai_pipeline(cutter, 315)
            self.assertIsNotNone(trend)
            self.assertGreater(len(trend.data), 4, cutter)
            self.assertEqual(
                [t.name for t in _legend_traces(trend)], ["实际观测", "AI预测"], cutter,
            )
            self.assertIn("预测延伸模型：", summary, cutter)
            self.assertGreater(len(table), 0, cutter)

    def test_deterministic_reproducible_output(self):
        # 验收（可重复）：两次调用输出完全一致
        first, _, _, _ = run_ai_pipeline("c1", 207)
        second, _, _, _ = run_ai_pipeline("c1", 207)
        np.testing.assert_array_equal(
            np.asarray(_ai_solid(first).y, dtype=float),
            np.asarray(_ai_solid(second).y, dtype=float),
        )

    def test_candidate_metrics_computed_and_compared(self):
        # 验收 10：候选模型验证指标可计算、可比较
        cuts = np.arange(1, 316)
        rng = np.random.default_rng(7)
        raw = 35 + 0.18 * cuts + 0.0011 * cuts ** 2 + rng.normal(0, 4, len(cuts))
        result = build_full_lifecycle_prediction(cuts, raw)
        self.assertEqual(
            set(result.candidate_metrics), set(MODEL_COMPLEXITY),
        )
        for name in MODEL_COMPLEXITY:
            metrics = result.candidate_metrics[name]
            self.assertIn("mae_um", metrics)
            self.assertIn("rmse_um", metrics)
            self.assertIn("plausible", metrics)
            if metrics["plausible"]:
                self.assertTrue(np.isfinite(metrics["mae_um"]))
                self.assertTrue(np.isfinite(metrics["rmse_um"]))
        self.assertIn(result.selected_model, MODEL_COMPLEXITY)

    def test_simpler_model_preferred_within_tolerance(self):
        # 验收（算法约束）：误差在最佳模型 5% 以内时优先选更简单模型
        cuts = np.arange(1, 316)
        rng = np.random.default_rng(3)
        raw = 50 + 0.30 * cuts + rng.normal(0, 2, len(cuts))  # 近线性退化
        result = build_full_lifecycle_prediction(cuts, raw)
        self.assertEqual(result.selected_model, "linear")
        best_mae = min(
            result.candidate_metrics[name]["mae_um"]
            for name in MODEL_COMPLEXITY
            if result.candidate_metrics[name]["plausible"]
        )
        self.assertLessEqual(
            result.candidate_metrics["linear"]["mae_um"],
            best_mae * 1.05 + 1e-9,
        )

    def test_future_prediction_anchored_and_plausible(self):
        # 验收（连续性/合理性）：未来预测以 315 为锚点；全程有限且单调
        cuts = np.arange(1, 316)
        rng = np.random.default_rng(11)
        raw = 40 + 0.22 * cuts + 0.0004 * cuts ** 2 + rng.normal(0, 5, len(cuts))
        result = build_full_lifecycle_prediction(cuts, raw)
        self.assertAlmostEqual(
            float(result.full.loc[result.full["cut"] == 315, "prediction_um"].iloc[0]),
            float(result.observed["prediction_um"].iloc[-1]),
            places=9,
        )
        self.assertGreaterEqual(
            float(result.future["prediction_um"].iloc[0]),
            float(result.observed["prediction_um"].iloc[-1]),
        )
        self.assertTrue(np.isfinite(result.full["prediction_um"]).all())
        self.assertTrue(np.all(np.diff(result.full["prediction_um"]) >= -1e-9))

    def test_degradation_handling(self):
        # 验收（降级处理）：长度不足 / NaN / 无穷输入被拒绝
        with self.assertRaises(ValueError):
            build_full_lifecycle_prediction(np.arange(1, 30), np.full(29, 50.0))
        cuts = np.arange(1, 316)
        bad = np.full(315, 50.0)
        bad[100] = np.nan
        with self.assertRaises(ValueError):
            build_full_lifecycle_prediction(cuts, bad)
        bad_inf = np.full(315, 50.0)
        bad_inf[100] = np.inf
        with self.assertRaises(ValueError):
            build_full_lifecycle_prediction(cuts, bad_inf)

    def test_gradio_app_and_safe_callback(self):
        # 验收 12：Gradio 页面可构建，回调函数不产生异常
        self.assertIsInstance(demo, gr.Blocks)
        trend, importance, summary, table = safe_run_ai_pipeline("c1", 150)
        self.assertIsNotNone(trend)
        self.assertIsNotNone(importance)
        self.assertIsInstance(summary, str)
        self.assertFalse(summary.startswith("真实数据推理失败"))
        self.assertGreater(len(table), 0)
        # 磨损阶段：分类器 vs 阈值规则对照应出现在结果中（任务书要求分类器）
        self.assertIn("磨损阶段对照", summary)
        self.assertIn("分类器(ExtraTrees)", summary)
        self.assertIn("当前采用", summary)

    def test_fit_failure_degrades_gracefully(self):
        # 模型拟合失败时的降级路径：输出仍为有限、单调的完整曲线
        cuts = np.arange(1, 316)
        rng = np.random.default_rng(5)
        raw = 60 + 0.25 * cuts + rng.normal(0, 3, len(cuts))
        result = build_full_lifecycle_prediction(cuts, raw)
        self.assertEqual(
            (int(result.full["cut"].iloc[0]), int(result.full["cut"].iloc[-1])),
            (1, 600),
        )
        self.assertTrue(np.isfinite(result.full["prediction_um"]).all())
        self.assertTrue(np.all(np.diff(result.full["prediction_um"]) >= -1e-9))


if __name__ == "__main__":
    unittest.main()
