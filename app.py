from __future__ import annotations

from pathlib import Path
import json
import os
from threading import Event

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _install_gradio_schema_compatibility() -> None:
    """Let Gradio 4.44 consume JSON Schema emitted by Pydantic 2.11+.

    Newer Pydantic versions may represent ``additionalProperties`` as a
    boolean.  Gradio 4.44's schema formatter assumes every nested schema is a
    mapping and crashes while serving the landing page.  Keep this small
    runtime guard so an already-created environment remains usable; fresh
    installs are additionally protected by the pydantic constraint in
    requirements.txt.
    """
    from gradio_client import utils as client_utils

    original = client_utils._json_schema_to_python_type
    if getattr(original, "_tool_wear_bool_schema_compat", False):
        return

    def compatible(schema, defs):
        if isinstance(schema, bool):
            return "Any" if schema else "None"
        return original(schema, defs)

    compatible._tool_wear_bool_schema_compat = True
    client_utils._json_schema_to_python_type = compatible


def _install_gradio_template_compatibility() -> None:
    """Bridge Gradio 4.44's template call to Starlette 1.x's signature."""
    from starlette.templating import Jinja2Templates

    original = Jinja2Templates.TemplateResponse
    if getattr(original, "_tool_wear_legacy_template_compat", False):
        return

    def compatible(self, *args, **kwargs):
        # Gradio 4.44 passes (name, context, ...); Starlette 1.x expects
        # (request, name, context, ...).
        if args and isinstance(args[0], str):
            name = args[0]
            context = args[1] if len(args) > 1 else kwargs.pop("context", {})
            request = context.get("request")
            return original(self, request, name, context, *args[2:], **kwargs)
        return original(self, *args, **kwargs)

    compatible._tool_wear_legacy_template_compat = True
    Jinja2Templates.TemplateResponse = compatible


_install_gradio_schema_compatibility()
_install_gradio_template_compatibility()

from src.data_loader import load_multisensor_csv, summarize_data
from src.preprocessing import lowpass_filter, slice_window, zscore_normalize
from src.feature_extraction import extract_basic_features
from src.fusion import feature_concatenation
from src.model import load_model_artifact, predict_phm2010
from src.phm2010_features import extract_phm2010_features
from src.wear_curve import build_full_lifecycle_prediction
from src.remaining_life import estimate_remaining_life
from src.phm2010 import (
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    FIELD_LABELS,
    MAX_PROJECTION_CUT,
    RAPID_WEAR_THRESHOLD_UM,
    build_wear_projection,
    load_phm2010_features,
    wear_stage,
)

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "data" / "demo_multisensor.csv"
PHM_DATA = ROOT / "data" / "phm2010" / "train_features.csv"
MODEL_PATH = ROOT / "models" / "phm2010_wear_regressor.joblib"
METRICS_PATH = ROOT / "reports" / "phm2010_metrics.json"
PREDICTIONS_PATH = ROOT / "reports" / "phm2010_loco_predictions.csv"

PHM_DF = load_phm2010_features(PHM_DATA)
MODEL_ARTIFACT = load_model_artifact(MODEL_PATH)
METRICS = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
LOCO_PREDICTIONS = pd.read_csv(PREDICTIONS_PATH)
SELECTED_MODEL = METRICS["selected_model"]


def _read_input(file_obj):
    path = file_obj if file_obj else DEMO
    return load_multisensor_csv(path)


SIGNAL_LABELS = {"force": "切削力", "vibration": "振动", "ae": "声发射"}

_BASIC_STAT_LABELS = {
    "mean": "均值", "std": "标准差", "rms": "均方根", "peak": "峰值",
    "ptp": "峰峰值", "skew": "偏度", "kurtosis": "峭度",
    "dominant_freq_hz": "主频(Hz)", "spectral_energy": "谱能量",
}
# 27 维基础特征的中文标签（按通道分组：切削力-* / 振动-* / 声发射-*）
BASIC_FEATURE_LABELS = {
    f"{col}_{stat}": f"{label}-{stat_label}"
    for col, label in SIGNAL_LABELS.items()
    for stat, stat_label in _BASIC_STAT_LABELS.items()
}


def _stage_comparison_note(prediction: dict) -> str:
    """磨损阶段对照：分类器(ExtraTrees) vs 阈值规则（含留一验证准确率）。"""
    classifier_stage = prediction.get("stage_classifier_prediction")
    if not classifier_stage:
        return ""
    stage_accuracy = MODEL_ARTIFACT.get("stage_accuracy", {})
    thr_acc = stage_accuracy.get("threshold_rule")
    clf_acc = stage_accuracy.get("classifier")
    thr = f"{thr_acc:.1%}" if thr_acc is not None else "—"
    clf = f"{clf_acc:.1%}" if clf_acc is not None else "—"
    deployed = "分类器(ExtraTrees)" if prediction.get("stage_source") == "classifier" else "阈值规则"
    return (
        f"磨损阶段对照：阈值规则={prediction['wear_stage']}（留一验证 {thr}）｜"
        f"分类器(ExtraTrees)={classifier_stage}（留一验证 {clf}）\n"
        f"当前采用：{deployed}（验证准确率更高者）\n"
    )


# ---------------------------------------------------------------------------
# 磨损趋势图：两条概念曲线（实际观测 vs AI 预测）
#
# 布局采用 Plotly paper 坐标显式排布（等价于 constrained_layout 的作用），
# 避免标题 / 图例 / 阈值标注 / 停止点标注互相遮挡。
# ---------------------------------------------------------------------------

_OBSERVED_COLOR = "#075985"  # 实际观测：蓝色
_AI_COLOR = "#c24135"        # AI 预测：红色（实线 1-315，虚线 315-600）
_FONT_FAMILY = "Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"


def build_wear_trend_figure(
    cutter: str,
    cut: int,
    measured: pd.DataFrame,
    lifecycle_prediction,
    last_real_cut: int,
    is_projection: bool,
    predicted_current_wear: float,
    actual_current_wear: float | None,
) -> go.Figure:
    """Build the two-panel wear trend figure.

    上图：完整生命周期（1-600），同时显示真实观测、AI 历史拟合实线、
          AI 未来预测虚线、两条磨损阈值线、第 315 次分界线与预计停用点。
    下图：历史观测区间放大（1-315），突出真实数据的波动与 AI 趋势提取。

    图例只保留“实际观测 / AI预测”两个条目；阈值线、分界线与停止点
    使用简洁的图上标注，避免文字重叠与图例拥挤。
    """
    predicted_observed = lifecycle_prediction.observed
    predicted_future = lifecycle_prediction.future
    predicted_full = lifecycle_prediction.full
    threshold_cut = lifecycle_prediction.threshold_cut

    max_life_wear = max(
        float(measured["max_wear"].max()),
        float(predicted_full["prediction_um"].max()),
        RAPID_WEAR_THRESHOLD_UM,
    )
    y_axis_max = max_life_wear * 1.08
    zoom_values = pd.concat([
        measured["max_wear"], predicted_observed["prediction_um"],
    ])
    zoom_min = max(0.0, float(zoom_values.min()) * 0.88)
    zoom_max = float(zoom_values.max()) * 1.10

    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.64, 0.36],
        vertical_spacing=0.10,
    )

    # ---- 上图：实际观测曲线（真实 PHM2010 数据，1-315，不做任何平滑） ----
    # 注意：x/y 必须传 Python list 而非 pandas Series —— Gradio 会把 numpy/pandas
    # 数组压缩成 bdata 二进制编码，旧版 plotly.js（Gradio 4.44 内置 2.24.x）对
    # bdata 坐标绘制折线存在缺陷（只显示标记、不显示连线），传 list 可完全规避。
    fig.add_trace(go.Scatter(
        x=measured["cut"].tolist(), y=measured["max_wear"].tolist(),
        mode="lines+markers",
        name="实际观测", legendgroup="observed",
        line={"color": _OBSERVED_COLOR, "width": 2.2},
        marker={"size": 4, "color": _OBSERVED_COLOR, "opacity": 0.6},
        hovertemplate="第 %{x} 次切削<br>真实磨损 %{y:.2f} μm<extra></extra>",
    ), row=1, col=1)

    # ---- 上图：AI 历史拟合（红色实线，1-315，单调不下降） ----
    fig.add_trace(go.Scatter(
        x=predicted_observed["cut"].tolist(),
        y=predicted_observed["prediction_um"].tolist(),
        mode="lines", name="AI预测", legendgroup="ai_prediction",
        line={"color": _AI_COLOR, "width": 3},
        hovertemplate="第 %{x} 次切削<br>AI 预测 %{y:.2f} μm<extra></extra>",
    ), row=1, col=1)

    # ---- 上图：AI 未来延伸（红色虚线，315-600，与实线在 315 严格衔接） ----
    fig.add_trace(go.Scatter(
        x=[last_real_cut, *predicted_future["cut"].tolist()],
        y=[
            float(predicted_observed["prediction_um"].iloc[-1]),
            *predicted_future["prediction_um"].tolist(),
        ],
        mode="lines", name="AI预测", legendgroup="ai_prediction",
        showlegend=False,
        line={"color": _AI_COLOR, "width": 3, "dash": "dash"},
        hovertemplate="第 %{x} 次切削<br>AI 延伸预测 %{y:.2f} μm<extra></extra>",
    ), row=1, col=1)

    # ---- 下图：同一套视觉规则的放大视图（1-315） ----
    fig.add_trace(go.Scatter(
        x=measured["cut"].tolist(), y=measured["max_wear"].tolist(),
        mode="lines+markers",
        name="实际观测", legendgroup="observed", showlegend=False,
        line={"color": _OBSERVED_COLOR, "width": 2.0},
        marker={"size": 4.5, "color": _OBSERVED_COLOR, "opacity": 0.65},
        hovertemplate="第 %{x} 次切削<br>真实磨损 %{y:.2f} μm<extra></extra>",
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=predicted_observed["cut"].tolist(),
        y=predicted_observed["prediction_um"].tolist(),
        mode="lines", name="AI预测", legendgroup="ai_prediction",
        showlegend=False,
        line={"color": _AI_COLOR, "width": 2.6},
        hovertemplate="第 %{x} 次切削<br>AI 预测 %{y:.2f} μm<extra></extra>",
    ), row=2, col=1)

    # ---- 当前切削次数标记（≤315 时同时标记实际值与 AI 值；>315 仅 AI） ----
    for row in (1, 2):
        if is_projection and row == 2:
            continue  # 投影区间超出下图范围，不伪造观测点
        if not is_projection:
            fig.add_trace(go.Scatter(
                x=[cut], y=[actual_current_wear], mode="markers",
                name="当前真实值", showlegend=False,
                marker={
                    "size": 11, "color": _OBSERVED_COLOR, "symbol": "circle",
                    "line": {"color": "white", "width": 2},
                },
                hovertemplate=(
                    f"第 {cut} 次切削<br>真实磨损 {actual_current_wear:.2f} μm"
                    f"<br>预测误差 {predicted_current_wear - actual_current_wear:+.2f} μm"
                    "<extra></extra>"
                ),
            ), row=row, col=1)
        fig.add_trace(go.Scatter(
            x=[cut], y=[predicted_current_wear], mode="markers",
            name="当前预测延伸值" if is_projection else "当前预测值",
            showlegend=False,
            marker={
                "size": 12, "color": _AI_COLOR, "symbol": "diamond",
                "line": {"color": "white", "width": 2},
            },
            hovertemplate=(
                (f"第 {cut} 次切削<br>预测延伸 {predicted_current_wear:.2f} μm"
                 if is_projection else
                 f"第 {cut} 次切削<br>AI预测 {predicted_current_wear:.2f} μm"
                 f"<br>预测误差 {predicted_current_wear - actual_current_wear:+.2f} μm")
                + "<extra></extra>"
            ),
        ), row=row, col=1)

    # ---- 磨损阈值线（上图带标签、下图仅细线） ----
    fig.add_hline(
        y=100.0, line_dash="dot", line_color="#b48805", line_width=1.4,
        row=1, col=1,
    )
    fig.add_annotation(
        x=1.0, y=100.0, xref="x domain", yref="y",
        text="100 μm 阈值", showarrow=False,
        xanchor="right", yanchor="top",
        font={"color": "#92400e", "size": 11.5},
        bgcolor="rgba(255,255,255,0.85)", borderpad=3,
    )
    fig.add_hline(
        y=RAPID_WEAR_THRESHOLD_UM, line_dash="dot",
        line_color="#b42318", line_width=1.4, row=1, col=1,
    )
    fig.add_annotation(
        x=1.0, y=RAPID_WEAR_THRESHOLD_UM, xref="x domain", yref="y",
        text="200 μm 停用阈值", showarrow=False,
        xanchor="right", yanchor="bottom",
        font={"color": "#b42318", "size": 11.5},
        bgcolor="rgba(255,255,255,0.85)", borderpad=3,
    )
    for boundary in (100.0, RAPID_WEAR_THRESHOLD_UM):
        fig.add_hline(
            y=boundary, line_dash="dot",
            line_color="#b48805" if boundary == 100.0 else "#b42318",
            line_width=1, row=2, col=1,
        )

    # ---- 第 315 次：观测 / 未来预测分界线（低调） ----
    fig.add_vline(
        x=last_real_cut, line_dash="dot", line_color="#94a3b8",
        line_width=1.2, row=1, col=1,
    )
    fig.add_annotation(
        x=last_real_cut, y=0.955, xref="x", yref="paper",
        text="已观测 | 未来预测", showarrow=False,
        xanchor="center", yanchor="middle",
        font={"color": "#64748b", "size": 11},
        bgcolor="rgba(255,255,255,0.85)", borderpad=3,
    )

    # ---- 预计停用点（预测曲线首次达到停用阈值的位置） ----
    if threshold_cut is not None and threshold_cut <= MAX_PROJECTION_CUT:
        threshold_wear = float(
            predicted_full.loc[
                predicted_full["cut"] == threshold_cut, "prediction_um"
            ].iloc[0]
        )
        fig.add_trace(go.Scatter(
            x=[threshold_cut], y=[threshold_wear], mode="markers",
            name="预计停用点", showlegend=False,
            marker={
                "size": 12, "color": "#b42318", "symbol": "x",
                "line": {"width": 2},
            },
            hovertemplate=(
                f"预计第 {threshold_cut} 次达到停用阈值"
                f"<br>预测磨损 {threshold_wear:.2f} μm<extra></extra>"
            ),
        ), row=1, col=1)
        # 标注框放在曲线上方空白处，避免遮挡右侧上升的曲线、右缘标签
        # 以及 c6 这类真实磨损在 315 前已突破 200 μm 的高位观测曲线
        ax = -72 if (threshold_cut < 370 or threshold_cut > 500) else 72
        fig.add_annotation(
            x=threshold_cut, y=threshold_wear, xref="x", yref="y",
            text=f"预计停用<br>第 {threshold_cut} 次",
            showarrow=True, arrowhead=2, arrowsize=1,
            arrowcolor="#b42318",
            ax=ax, ay=-80,
            bgcolor="rgba(255,255,255,0.92)", bordercolor="#d9a29d",
            borderpad=4, font={"color": "#8f2018", "size": 11.5},
        )

    # ---- 图例（只保留两个主要条目，置于底部空白区） ----
    fig.update_layout(
        title={
            "text": f"{cutter.upper()} 实际观测与 AI 全生命周期预测（PHM2010）",
            "x": 0.5, "xanchor": "center", "y": 0.985,
            "font": {"size": 16.5},
        },
        height=820,
        margin={"l": 72, "r": 28, "t": 58, "b": 92},
        font={"family": _FONT_FAMILY, "size": 12},
        legend={
            "orientation": "h", "yanchor": "bottom", "y": 0.055,
            "xanchor": "center", "x": 0.5,
            "bgcolor": "rgba(255,255,255,0.9)",
            "bordercolor": "#cbd5e1", "borderwidth": 1,
        },
        hovermode="x unified",
        template="plotly_white",
        uirevision=f"{cutter}-{cut}",
    )

    # ---- 面板说明（左上角小字，避开曲线与图例） ----
    fig.add_annotation(
        x=0.015, y=0.965, xref="paper", yref="paper",
        text="完整生命周期趋势（第 1–600 次）", showarrow=False,
        xanchor="left", yanchor="top",
        font={"color": "#334155", "size": 13},
    )
    fig.add_annotation(
        x=0.015, y=0.335, xref="paper", yref="paper",
        text="历史观测区间放大（第 1–315 次）", showarrow=False,
        xanchor="left", yanchor="top",
        font={"color": "#334155", "size": 13},
    )

    fig.update_xaxes(
        title_text="切削次数", range=[1, MAX_PROJECTION_CUT],
        row=1, col=1,
    )
    fig.update_yaxes(
        title_text="最大后刀面磨损 / μm", range=[0, y_axis_max],
        row=1, col=1,
    )
    fig.update_xaxes(
        title_text="切削次数", range=[1, last_real_cut],
        row=2, col=1,
    )
    fig.update_yaxes(
        title_text="最大后刀面磨损 / μm", range=[zoom_min, zoom_max],
        row=2, col=1,
    )
    return fig


def run_ai_pipeline(cutter: str, cut: int):
    cutter_df = PHM_DF[PHM_DF["cutter"] == cutter].copy()
    if cutter_df.empty:
        raise ValueError(f"未知刀具：{cutter}")
    cut = int(cut)
    if cut < 1 or cut > MAX_PROJECTION_CUT:
        raise ValueError(f"切削次数必须在 1–{MAX_PROJECTION_CUT} 之间")
    projection, projection_info = build_wear_projection(cutter_df)
    last_real_cut = projection_info["last_real_cut"]
    is_projection = cut > last_real_cut
    cv = LOCO_PREDICTIONS[
        (LOCO_PREDICTIONS["cutter"] == cutter)
        & (LOCO_PREDICTIONS["model"] == SELECTED_MODEL)
    ].sort_values("cut")
    lifecycle_prediction = build_full_lifecycle_prediction(
        cv["cut"], cv["prediction_um"],
        last_observed_cut=last_real_cut,
        max_cut=MAX_PROJECTION_CUT,
        rapid_wear_threshold_um=RAPID_WEAR_THRESHOLD_UM,
    )

    selected = cutter_df[cutter_df["cut"] == min(cut, last_real_cut)].iloc[[0]]
    if is_projection:
        current_wear_um = float(
            lifecycle_prediction.full.loc[
                lifecycle_prediction.full["cut"] == cut, "prediction_um"
            ].iloc[0]
        )
        prediction = {
            "wear_um": current_wear_um,
            "vb_mm": current_wear_um / 1000.0,
            "wear_stage": wear_stage(current_wear_um),
            "model_name": "AI预测曲线后期延伸",
        }
    else:
        prediction = predict_phm2010(selected, MODEL_ARTIFACT)
        current_wear_um = float(selected["max_wear"].iloc[0])
    current_stage = wear_stage(current_wear_um)
    stage_note = (
        ""
        if is_projection
        else _stage_comparison_note(prediction)
    )
    usability = "建议立即停用/换刀" if current_wear_um >= RAPID_WEAR_THRESHOLD_UM else "可继续使用并加强监测"

    measured = cutter_df.sort_values("cut")
    predicted_full = lifecycle_prediction.full
    threshold_cut = lifecycle_prediction.threshold_cut
    rul = estimate_remaining_life(lifecycle_prediction, cut)
    predicted_current_wear = float(
        predicted_full.loc[predicted_full["cut"] == cut, "prediction_um"].iloc[0]
    )
    actual_current_wear = None if is_projection else float(selected["max_wear"].iloc[0])
    trend = build_wear_trend_figure(
        cutter=cutter,
        cut=cut,
        measured=measured,
        lifecycle_prediction=lifecycle_prediction,
        last_real_cut=last_real_cut,
        is_projection=is_projection,
        predicted_current_wear=predicted_current_wear,
        actual_current_wear=actual_current_wear,
    )

    importances = pd.DataFrame({
        "feature": [FEATURE_LABELS[col] for col in FEATURE_COLUMNS],
        "importance": MODEL_ARTIFACT["model"].feature_importances_,
    }).sort_values("importance")
    importance_fig = go.Figure(go.Bar(
        x=importances["importance"], y=importances["feature"], orientation="h",
        marker_color="#356f92",
    ))
    importance_fig.update_layout(
        title="最终模型特征重要性",
        xaxis_title="相对重要性",
        yaxis_title="",
        height=470,
        margin={"l": 135, "r": 20, "t": 60, "b": 45},
    )

    overall = METRICS["validation"][SELECTED_MODEL]["overall"]
    fold = METRICS["validation"][SELECTED_MODEL]["folds"][cutter]
    summary = (
        f"数据集：PHM2010 CNC 铣削刀具磨损真实数据\n"
        f"当前刀具：{cutter.upper()} / 第 {cut} 次切削\n"
        f"数据类型：{'316–600次趋势外推' if is_projection else 'PHM2010真实测量样本'}\n"
        f"当前磨损：{current_wear_um:.2f} μm ({current_wear_um / 1000:.4f} mm)\n"
        f"当前磨损阶段：{current_stage}\n"
        f"{stage_note}"
        f"使用建议：{usability}\n"
        f"AI/趋势估计：{prediction['wear_um']:.2f} μm ({prediction['vb_mm']:.4f} mm)，"
        f"对应阶段 {prediction['wear_stage']}\n"
        f"模型：{prediction['model_name']}\n\n"
        f"急剧磨损/建议停用阈值：{RAPID_WEAR_THRESHOLD_UM:.0f} μm\n"
        f"AI完整预测曲线首次达到阈值：第 {threshold_cut} 次\n"
        f"预计剩余可切削次数：{rul['remaining_cuts']} 次"
        f"（三模型停用点区间 "
        f"{rul['interval'][0] if rul['interval'][0] is not None else '—'}"
        f"–{rul['interval'][1] if rul['interval'][1] is not None else '—'} 次）\n"
        f"预测延伸模型：{lifecycle_prediction.selected_model_label}\n"
        f"后期时序回测：MAE {lifecycle_prediction.validation_mae_um:.2f} μm，"
        f"RMSE {lifecycle_prediction.validation_rmse_um:.2f} μm\n"
        f"第315次AI趋势值：{lifecycle_prediction.observed['prediction_um'].iloc[-1]:.2f} μm\n"
        f"第600次AI预测值：{lifecycle_prediction.predicted_wear_at_600_um:.2f} μm\n"
        f"说明：模型评价指标使用原始留一刀具预测；单调约束仅用于生命周期趋势展示；"
        f"模型输入特征不包含声发射(AE)通道。\n\n"
        f"留一刀具总体验证：MAE {overall['mae_um']:.2f} μm，"
        f"RMSE {overall['rmse_um']:.2f} μm，R² {overall['r2']:.3f}，"
        f"阶段准确率 {overall['stage_accuracy']:.1%}\n"
        f"以 {cutter.upper()} 为未见测试刀具：MAE {fold['mae_um']:.2f} μm，"
        f"R² {fold['r2']:.3f}"
    )
    if is_projection:
        feature_table = pd.DataFrame({
            "字段": [
                "刀具编号", "切削次数", "数据类型", "外推磨损（μm）",
                "最后真实刀次", "预测延伸模型", "回测MAE（μm）",
                "第600次预测磨损（μm）", "建议停用刀次",
            ],
            "数值": [
                cutter, cut, "趋势外推", round(current_wear_um, 4),
                last_real_cut, lifecycle_prediction.selected_model_label,
                round(lifecycle_prediction.validation_mae_um, 4),
                round(lifecycle_prediction.predicted_wear_at_600_um, 4), threshold_cut,
            ],
        })
    else:
        feature_table = selected[["cutter", "cut", "max_wear"] + FEATURE_COLUMNS].T.reset_index()
        feature_table.columns = ["字段", "数值"]
        feature_table["字段"] = feature_table["字段"].map(FIELD_LABELS)
    return trend, importance_fig, summary, feature_table


def safe_run_ai_pipeline(*args):
    try:
        return run_ai_pipeline(*args)
    except (ValueError, FileNotFoundError, TypeError) as exc:
        return None, None, f"真实数据推理失败：{exc}", pd.DataFrame()


def run_pipeline(file_obj, start_s, end_s, normalize, apply_filter, cutoff_hz):
    df = _read_input(file_obj)
    info = summarize_data(df)
    start_s = max(float(start_s or 0), float(df["timestamp"].min()))
    end_s = min(float(end_s or df["timestamp"].max()), float(df["timestamp"].max()))
    win = slice_window(df, start_s, end_s)
    processed = win.copy()
    if apply_filter:
        if cutoff_hz is None:
            raise ValueError("启用低通滤波时必须填写截止频率")
        processed = lowpass_filter(
            processed,
            sample_rate_hz=info["sample_rate_hz"],
            cutoff_hz=float(cutoff_hz),
        )
    if normalize:
        processed = zscore_normalize(processed)

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07)
    show_processed = normalize or apply_filter
    for row, col in enumerate(SIGNAL_LABELS, start=1):
        fig.add_trace(
            go.Scatter(
                x=win["timestamp"], y=win[col], mode="lines",
                name=f"{SIGNAL_LABELS[col]} - 原始", legendgroup=col,
            ),
            row=row, col=1,
        )
        if show_processed:
            fig.add_trace(
                go.Scatter(
                    x=processed["timestamp"], y=processed[col], mode="lines",
                    name=f"{SIGNAL_LABELS[col]} - 处理后", legendgroup=col,
                    line={"dash": "dot"},
                ),
                row=row, col=1,
            )
        fig.update_yaxes(title_text=SIGNAL_LABELS[col], row=row, col=1)
    fig.update_layout(
        title="三路传感器窗口波形（原始/处理后对比）",
        height=650,
        legend=dict(orientation="h"),
        margin=dict(l=40, r=20, t=55, b=40),
    )
    fig.update_xaxes(title_text="时间 / s", row=3, col=1)

    sensor_features = [extract_basic_features(processed, columns=[col]) for col in SIGNAL_LABELS]
    feats = feature_concatenation(*sensor_features)
    # 真模型推理：按 PHM2010 定义在原始窗口上提取 12 特征（滤波/归一化只影响波形展示，
    # 不改变特征分布），用已训练的 GBDT 预测磨损量。
    phm_features, channel_warnings = extract_phm2010_features(win)
    phm_pred = predict_phm2010(phm_features, MODEL_ARTIFACT)
    margin_um = max(0.0, RAPID_WEAR_THRESHOLD_UM - phm_pred["wear_um"])
    channel_note = (
        "通道：4通道（force_x/force_y/vib_x/vib_y），特征与 PHM2010 训练分布一致"
        if not channel_warnings else "通道提示：" + "；".join(channel_warnings)
    )
    summary = (
        f"数据行数：{info['rows']}\n"
        f"时长：{info['duration_s']:.3f} s\n"
        f"估计采样率：{info['sample_rate_hz']:.1f} Hz\n"
        f"当前窗口：{start_s:.3f}–{end_s:.3f} s\n"
        f"有效窗口样本：{len(win)}\n"
        f"预处理：滤波={'是' if apply_filter else '否'}，归一化={'是' if normalize else '否'}\n"
        f"融合：基础特征 27 维 = 力/振动/AE 三通道各 9 维（特征级拼接，见下方表格）；"
        f"真模型输入 12 维 = 力+振动（不含 AE）\n"
        f"真模型推理：{phm_pred['wear_um']:.2f} μm ({phm_pred['vb_mm']:.4f} mm)，"
        f"阶段 {phm_pred['wear_stage']}\n"
        f"{_stage_comparison_note(phm_pred)}"
        f"模型：{phm_pred['model_name']}（PHM2010 训练，迁移到本窗口）\n"
        f"距离停用阈值({RAPID_WEAR_THRESHOLD_UM:.0f} μm)余量：{margin_um:.2f} μm\n"
        f"{channel_note}\n"
        f"说明：上传数据为合成/自采时，预测为 PHM2010 模型的迁移估计，"
        f"跨平台泛化需在自有实验数据上重新标定。"
    )
    display_feats = feats.rename(columns=BASIC_FEATURE_LABELS)
    display_phm = phm_features.rename(columns=FEATURE_LABELS)
    return fig, display_feats.round(5), display_phm.round(6), summary


def safe_run_pipeline(*args):
    try:
        return run_pipeline(*args)
    except (ValueError, FileNotFoundError, TypeError) as exc:
        return None, pd.DataFrame(), pd.DataFrame(), f"输入或处理失败：{exc}"


with gr.Blocks(title="刀具磨损 AI 监测系统 V1.0") as demo:
    gr.Markdown("# 刀具磨损 AI 监测系统 V1.0\nPHM2010 真实数据、跨刀具验证、磨损回归与状态可视化。")
    with gr.Tabs():
        with gr.Tab("真实数据 AI 监测"):
            gr.Markdown(
                "### 数据融合说明（当前实现）\n"
                "PHM2010 主链路采用**特征级融合**：模型输入为力+振动双通道的 12 个跨通道统计量"
                "（`vib_x_std`、`force_x_p2p`、`force_y_mean` 等），由 Gradient Boosting 联合建模。"
                "磨损阶段在结果中**并列展示分类器(ExtraTrees)与阈值规则**的对照"
                "（留一验证准确率：阈值规则 80.6% > 分类器 73.1%，当前采用阈值规则）。"
                "**声发射(AE)通道暂未进入模型输入**；数据级融合、决策级融合属后续研究阶段。"
            )
            with gr.Row():
                cutter = gr.Dropdown(choices=["c1", "c4", "c6"], value="c1", label="刀具编号")
                cut = gr.Slider(
                    minimum=1, maximum=MAX_PROJECTION_CUT, step=1, value=1,
                    label="切削次数（1–315真实，316–600趋势外推）",
                )
            ai_run_btn = gr.Button("运行真实模型推理", variant="primary")
            trend_plot = gr.Plot(label="磨损趋势")
            importance_plot = gr.Plot(label="模型解释")
            ai_summary = gr.Textbox(label="AI 监测结果", lines=10, interactive=False)
            ai_features = gr.Dataframe(label="当前真实样本特征", interactive=False)
            ai_run_btn.click(
                safe_run_ai_pipeline,
                inputs=[cutter, cut],
                outputs=[trend_plot, importance_plot, ai_summary, ai_features],
            )
            demo.load(
                safe_run_ai_pipeline,
                inputs=[cutter, cut],
                outputs=[trend_plot, importance_plot, ai_summary, ai_features],
            )

        with gr.Tab("原始 CSV 波形诊断"):
            gr.Markdown(
                "### 模块用途\n"
                "本页是**原始传感器信号入口**（对应任务书第一阶段：信号预处理 + 时域/频域特征；"
                "第四阶段：波形可视化）。上传自采高频 CSV（至少含 `timestamp/force/vibration/ae`，"
                "建议含 `force_x/force_y/vib_x/vib_y` 分量）即可预览波形、提取融合特征并做真模型推理。\n"
                "### 数据融合方式（当前实现）\n"
                "- **特征级拼接**：力/振动/AE 三通道各提取 9 个时域+频域特征 → 27 维融合特征"
                "（下方『基础特征』表按通道分组展示）。\n"
                "- **真模型输入**：按 PHM2010 定义提取 12 维跨通道统计量（**力+振动，不含 AE**），"
                "由已训练的 GBDT 预测磨损量（迁移推理）。\n"
                "- 数据级融合、决策级融合暂未实现（属后续研究阶段）。"
            )
            with gr.Row():
                file_in = gr.File(label="上传同步CSV（可留空使用内置示例）", file_types=[".csv"], type="filepath")
                with gr.Column():
                    start = gr.Number(value=0.0, label="窗口起点 / s")
                    end = gr.Number(value=1.0, label="窗口终点 / s")
                    normalize = gr.Checkbox(value=False, label="进行 Z-score 归一化")
                    apply_filter = gr.Checkbox(value=False, label="应用 Butterworth 低通滤波")
                    cutoff = gr.Number(value=200.0, label="低通截止频率 / Hz")
                    run_btn = gr.Button("运行波形诊断")
            plot = gr.Plot(label="波形")
            feat_table = gr.Dataframe(label="基础特征（27维融合：切削力/振动/声发射 各9维）", interactive=False)
            phm_feat_table = gr.Dataframe(label="PHM2010同款特征（12维，力+振动，真模型输入）", interactive=False)
            summary = gr.Textbox(label="运行摘要", lines=12, interactive=False)
            run_btn.click(
                safe_run_pipeline,
                inputs=[file_in, start, end, normalize, apply_filter, cutoff],
                outputs=[plot, feat_table, phm_feat_table, summary],
            )

if __name__ == "__main__":
    server_port = int(os.environ.get("TOOL_WEAR_PORT", "7860"))
    open_browser = os.environ.get("TOOL_WEAR_OPEN_BROWSER", "1").lower() not in {
        "0", "false", "no",
    }
    demo.launch(
        server_name="127.0.0.1",
        server_port=server_port,
        show_error=True,
        inbrowser=open_browser,
        prevent_thread_lock=True,
    )
    try:
        Event().wait()
    except KeyboardInterrupt:
        demo.close()
