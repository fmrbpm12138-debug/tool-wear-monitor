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
from src.model import load_model_artifact, placeholder_prediction, predict_phm2010
from src.wear_curve import build_full_lifecycle_prediction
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
    usability = "建议立即停用/换刀" if current_wear_um >= RAPID_WEAR_THRESHOLD_UM else "可继续使用并加强监测"

    trend = make_subplots(
        rows=2, cols=1,
        row_heights=[0.62, 0.38],
        vertical_spacing=0.16,
        subplot_titles=(
            "完整生命周期：第1–600次",
            "真实观测区间放大：第1–315次",
        ),
    )
    measured = cutter_df.sort_values("cut")
    predicted_observed = lifecycle_prediction.observed
    predicted_future = lifecycle_prediction.future
    predicted_full = lifecycle_prediction.full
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

    trend.add_trace(go.Scatter(
        x=measured["cut"], y=measured["max_wear"], mode="lines+markers",
        name="实际观测曲线",
        legendgroup="observed",
        line={"color": "#075985", "width": 2.5},
        marker={"size": 3.5, "color": "#075985", "opacity": 0.55},
        hovertemplate="第 %{x} 次切削<br>真实磨损 %{y:.2f} μm<extra></extra>",
    ), row=1, col=1)
    trend.add_trace(go.Scatter(
        x=predicted_observed["cut"], y=predicted_observed["prediction_um"],
        mode="lines", name="AI预测曲线",
        legendgroup="ai_prediction",
        line={"color": "#c24135", "width": 3.5},
        hovertemplate="第 %{x} 次切削<br>AI 预测 %{y:.2f} μm<extra></extra>",
    ), row=1, col=1)
    trend.add_trace(go.Scatter(
        x=[last_real_cut, *predicted_future["cut"].tolist()],
        y=[
            float(predicted_observed["prediction_um"].iloc[-1]),
            *predicted_future["prediction_um"].tolist(),
        ],
        mode="lines", name="AI预测曲线",
        legendgroup="ai_prediction", showlegend=False,
        line={"color": "#c24135", "width": 3.5, "dash": "dash"},
        hovertemplate="第 %{x} 次切削<br>AI 延伸预测 %{y:.2f} μm<extra></extra>",
    ), row=1, col=1)

    trend.add_trace(go.Scatter(
        x=measured["cut"], y=measured["max_wear"], mode="lines+markers",
        name="实际观测曲线", legendgroup="observed", showlegend=False,
        line={"color": "#075985", "width": 2.5},
        marker={"size": 3.5, "color": "#075985", "opacity": 0.55},
        hovertemplate="第 %{x} 次切削<br>真实磨损 %{y:.2f} μm<extra></extra>",
    ), row=2, col=1)
    trend.add_trace(go.Scatter(
        x=predicted_observed["cut"], y=predicted_observed["prediction_um"],
        mode="lines", name="AI预测曲线",
        legendgroup="ai_prediction", showlegend=False,
        line={"color": "#c24135", "width": 3.5},
        hovertemplate="第 %{x} 次切削<br>AI 预测 %{y:.2f} μm<extra></extra>",
    ), row=2, col=1)

    predicted_current_wear = float(
        predicted_full.loc[predicted_full["cut"] == cut, "prediction_um"].iloc[0]
    )
    if not is_projection:
        actual_current_wear = float(selected["max_wear"].iloc[0])
        for row in (1, 2):
            trend.add_trace(go.Scatter(
                x=[cut], y=[actual_current_wear], mode="markers",
                name="当前真实值", showlegend=False,
                marker={
                    "size": 11, "color": "#075985", "symbol": "circle",
                    "line": {"color": "white", "width": 2},
                },
                hovertemplate=(
                    f"第 {cut} 次切削<br>真实磨损 {actual_current_wear:.2f} μm"
                    f"<br>预测误差 {predicted_current_wear - actual_current_wear:+.2f} μm"
                    "<extra></extra>"
                ),
            ), row=row, col=1)
            trend.add_trace(go.Scatter(
                x=[cut], y=[predicted_current_wear], mode="markers",
                name="当前预测值", showlegend=False,
                marker={
                    "size": 12, "color": "#c24135", "symbol": "diamond",
                    "line": {"color": "white", "width": 2},
                },
                hovertemplate=(
                    f"第 {cut} 次切削<br>AI预测 {predicted_current_wear:.2f} μm"
                    f"<br>预测误差 {predicted_current_wear - actual_current_wear:+.2f} μm"
                    "<extra></extra>"
                ),
            ), row=row, col=1)
    else:
        trend.add_trace(go.Scatter(
            x=[cut], y=[predicted_current_wear], mode="markers",
            name="当前预测延伸值", showlegend=False,
            marker={
                "size": 12, "color": "#c24135", "symbol": "diamond",
                "line": {"color": "white", "width": 2},
            },
            hovertemplate=(
                f"第 {cut} 次切削<br>预测延伸 {predicted_current_wear:.2f} μm"
                "<extra></extra>"
            ),
        ), row=1, col=1)

    trend.add_hline(
        y=100, line_dash="dot", line_color="#b48805", line_width=1.5,
        annotation_text="初期 / 正常分界 100 μm",
        annotation_position="bottom right",
        row=1, col=1,
    )
    trend.add_hline(
        y=RAPID_WEAR_THRESHOLD_UM,
        line_dash="dot",
        line_color="#b42318",
        line_width=1.5,
        annotation_text="建议停用阈值 200 μm",
        annotation_position="top right",
        row=1, col=1,
    )
    for boundary in (100, RAPID_WEAR_THRESHOLD_UM):
        trend.add_hline(
            y=boundary, line_dash="dot",
            line_color="#b48805" if boundary == 100 else "#b42318",
            line_width=1, row=2, col=1,
        )
    trend.add_vline(
        x=last_real_cut, line_dash="dot", line_color="#64748b",
        line_width=1.5, row=1, col=1,
    )
    trend.add_annotation(
        x=last_real_cut, y=y_axis_max * 0.80,
        xref="x", yref="y",
        text="真实数据截止<br>第315次", showarrow=True,
        arrowhead=2, ax=-62, ay=0,
        bgcolor="rgba(255,255,255,0.92)", bordercolor="#94a3b8",
        borderpad=4, font={"color": "#475569", "size": 12},
    )
    threshold_cut = lifecycle_prediction.threshold_cut
    if threshold_cut is not None and threshold_cut <= MAX_PROJECTION_CUT:
        threshold_wear = float(
            predicted_full.loc[
                predicted_full["cut"] == threshold_cut, "prediction_um"
            ].iloc[0]
        )
        trend.add_trace(go.Scatter(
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
        trend.add_annotation(
            x=threshold_cut, y=threshold_wear, xref="x", yref="y",
            text=f"预计停用<br>第 {threshold_cut} 次",
            showarrow=True, arrowhead=2, arrowsize=1,
            arrowcolor="#b42318",
            ax=-58 if threshold_cut > 500 else 58, ay=-48,
            bgcolor="rgba(255,255,255,0.9)", bordercolor="#d9a29d",
            borderpad=4, font={"color": "#8f2018", "size": 12},
        )
    trend.update_layout(
        title={
            "text": f"{cutter.upper()} 实际观测与AI全生命周期预测",
            "x": 0.5, "xanchor": "center", "y": 0.985,
        },
        height=790,
        margin={"l": 75, "r": 45, "t": 95, "b": 95},
        legend={
            "orientation": "h", "yanchor": "top", "y": -0.10,
            "xanchor": "center", "x": 0.5,
        },
        hovermode="x unified",
        template="plotly_white",
        uirevision=f"{cutter}-{cut}",
    )
    trend.update_xaxes(
        title_text="切削次数", range=[1, MAX_PROJECTION_CUT],
        fixedrange=False, row=1, col=1,
    )
    trend.update_yaxes(
        title_text="最大后刀面磨损 / μm", range=[0, y_axis_max],
        fixedrange=False, row=1, col=1,
    )
    trend.update_xaxes(
        title_text="切削次数", range=[1, last_real_cut],
        fixedrange=False, row=2, col=1,
    )
    trend.update_yaxes(
        title_text="最大后刀面磨损 / μm", range=[zoom_min, zoom_max],
        fixedrange=False, row=2, col=1,
    )
    trend.layout.annotations[0].update(y=0.935)
    trend.layout.annotations[1].update(y=0.335)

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
        f"使用建议：{usability}\n"
        f"AI/趋势估计：{prediction['wear_um']:.2f} μm ({prediction['vb_mm']:.4f} mm)，"
        f"对应阶段 {prediction['wear_stage']}\n"
        f"模型：{prediction['model_name']}\n\n"
        f"急剧磨损/建议停用阈值：{RAPID_WEAR_THRESHOLD_UM:.0f} μm\n"
        f"AI完整预测曲线首次达到阈值：第 {threshold_cut} 次\n"
        f"预测延伸模型：{lifecycle_prediction.selected_model_label}\n"
        f"后期时序回测：MAE {lifecycle_prediction.validation_mae_um:.2f} μm，"
        f"RMSE {lifecycle_prediction.validation_rmse_um:.2f} μm\n"
        f"第315次AI趋势值：{lifecycle_prediction.observed['prediction_um'].iloc[-1]:.2f} μm\n"
        f"第600次AI预测值：{lifecycle_prediction.predicted_wear_at_600_um:.2f} μm\n"
        f"说明：模型评价指标使用原始留一刀具预测；单调约束仅用于生命周期趋势展示。\n\n"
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
    pred = placeholder_prediction(feats)
    summary = (
        f"数据行数：{info['rows']}\n"
        f"时长：{info['duration_s']:.3f} s\n"
        f"估计采样率：{info['sample_rate_hz']:.1f} Hz\n"
        f"当前窗口：{start_s:.3f}–{end_s:.3f} s\n"
        f"有效窗口样本：{len(win)}\n"
        f"预处理：滤波={'是' if apply_filter else '否'}，归一化={'是' if normalize else '否'}\n"
        f"预测阶段：{pred['wear_stage']}\n"
        f"CSV诊断占位值：{pred['vb_mm']} mm\n"
        f"备注：{pred['note']}"
    )
    return fig, feats.round(5), summary


def safe_run_pipeline(*args):
    try:
        return run_pipeline(*args)
    except (ValueError, FileNotFoundError, TypeError) as exc:
        return None, pd.DataFrame(), f"输入或处理失败：{exc}"


with gr.Blocks(title="刀具磨损 AI 监测系统 V1.0") as demo:
    gr.Markdown("# 刀具磨损 AI 监测系统 V1.0\nPHM2010 真实数据、跨刀具验证、磨损回归与状态可视化。")
    with gr.Tabs():
        with gr.Tab("真实数据 AI 监测"):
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
            gr.Markdown("该页面用于检查同步高频 CSV。未上传文件时使用合成接口测试数据，结果不属于科研模型输出。")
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
            feat_table = gr.Dataframe(label="基础特征", interactive=False)
            summary = gr.Textbox(label="运行摘要", lines=8, interactive=False)
            run_btn.click(
                safe_run_pipeline,
                inputs=[file_in, start, end, normalize, apply_filter, cutoff],
                outputs=[plot, feat_table, summary],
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
