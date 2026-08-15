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

    selected = cutter_df[cutter_df["cut"] == min(cut, last_real_cut)].iloc[[0]]
    if is_projection:
        projected_row = projection[projection["cut"] == cut]
        current_wear_um = float(projected_row["projected_wear_um"].iloc[0])
        prediction = {
            "wear_um": current_wear_um,
            "vb_mm": current_wear_um / 1000.0,
            "wear_stage": wear_stage(current_wear_um),
            "model_name": "后期退化趋势外推",
        }
    else:
        prediction = predict_phm2010(selected, MODEL_ARTIFACT)
        current_wear_um = float(selected["max_wear"].iloc[0])
    current_stage = wear_stage(current_wear_um)
    usability = "建议立即停用/换刀" if current_wear_um >= RAPID_WEAR_THRESHOLD_UM else "可继续使用并加强监测"

    cv = LOCO_PREDICTIONS[
        (LOCO_PREDICTIONS["cutter"] == cutter)
        & (LOCO_PREDICTIONS["model"] == SELECTED_MODEL)
    ].sort_values("cut")
    trend = go.Figure()
    trend.add_trace(go.Scatter(
        x=cv["cut"], y=cv["max_wear"], mode="lines", name="真实最大磨损",
        line={"color": "#16736a", "width": 2},
    ))
    trend.add_trace(go.Scatter(
        x=cv["cut"], y=cv["prediction_um"], mode="lines", name="跨刀具验证预测",
        line={"color": "#d05a47", "width": 2},
    ))
    trend.add_trace(go.Scatter(
        x=projection["cut"], y=projection["projected_wear_um"], mode="lines",
        name="316–600次趋势外推",
        line={"color": "#8b5e3c", "width": 2, "dash": "dash"},
    ))
    trend.add_trace(go.Scatter(
        x=[cut], y=[current_wear_um], mode="markers", name="当前刀次",
        marker={"size": 11, "color": "#20252a", "symbol": "diamond"},
    ))
    trend.add_hline(y=100, line_dash="dot", line_color="#d4a72c", annotation_text="初期/正常 100 μm")
    trend.add_hline(
        y=RAPID_WEAR_THRESHOLD_UM,
        line_dash="dot",
        line_color="#b42318",
        annotation_text="建议停用阈值 200 μm",
    )
    trend.add_vrect(
        x0=last_real_cut + 0.5, x1=MAX_PROJECTION_CUT,
        fillcolor="#d9c7b8", opacity=0.15, line_width=0,
        annotation_text="趋势外推区间", annotation_position="top left",
    )
    threshold_cut = projection_info["threshold_cut"]
    if threshold_cut is not None and threshold_cut <= MAX_PROJECTION_CUT:
        trend.add_vline(
            x=threshold_cut, line_dash="dash", line_color="#b42318",
            annotation_text=f"预计停用：第{threshold_cut}次",
            annotation_position="top right",
        )
    trend.update_layout(
        title=f"{cutter.upper()} 全生命周期磨损趋势（留一刀具交叉验证）",
        xaxis_title="切削次数",
        yaxis_title="最大后刀面磨损 / μm",
        height=470,
        margin={"l": 55, "r": 25, "t": 60, "b": 45},
        legend={"orientation": "h"},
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
        f"使用建议：{usability}\n"
        f"AI/趋势估计：{prediction['wear_um']:.2f} μm ({prediction['vb_mm']:.4f} mm)，"
        f"对应阶段 {prediction['wear_stage']}\n"
        f"模型：{prediction['model_name']}\n\n"
        f"急剧磨损/建议停用阈值：{RAPID_WEAR_THRESHOLD_UM:.0f} μm\n"
        f"首次达到阈值：第 {threshold_cut} 次（{projection_info['threshold_source']}）\n"
        f"外推依据：最后 {projection_info['tail_size']} 个真实刀次，"
        f"后期增长率 {projection_info['late_life_slope_um_per_cut']:.3f} μm/次\n\n"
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
                "最后真实刀次", "最后真实磨损（μm）", "后期增长率（μm/次）",
                "建议停用刀次",
            ],
            "数值": [
                cutter, cut, "趋势外推", round(current_wear_um, 4),
                last_real_cut, round(projection_info["last_real_wear_um"], 4),
                round(projection_info["late_life_slope_um_per_cut"], 4), threshold_cut,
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
