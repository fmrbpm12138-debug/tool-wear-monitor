"""Analyze the wear-trend figure layout geometry (dev helper).

Converts data-coordinate anchors to paper coordinates and estimates text
bounding boxes to detect collisions, since the primary model cannot view
images directly.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from app import run_ai_pipeline  # noqa: E402


def _is_cjk(ch: str) -> bool:
    return 0x4E00 <= ord(ch) <= 0x9FFF or 0x3000 <= ord(ch) <= 0x303F


def text_width_px(text: str, font_size: float) -> float:
    w = 0.0
    for ch in text:
        w += font_size if _is_cjk(ch) or ch in "（）：/·|" else 0.58 * font_size
    return w


def data_to_paper_x(fig, row: int, x: float) -> float:
    axis = fig.layout["xaxis"] if row == 1 else fig.layout["xaxis2"]
    dom = axis.domain
    rng = axis.range or [1, 600]
    return dom[0] + (x - rng[0]) / (rng[1] - rng[0]) * (dom[1] - dom[0])


def data_to_paper_y(fig, row: int, y: float) -> float:
    axis = fig.layout["yaxis"] if row == 1 else fig.layout["yaxis2"]
    dom = axis.domain
    rng = axis.range or [0, 300]
    return dom[0] + (y - rng[0]) / (rng[1] - rng[0]) * (dom[1] - dom[0])


def boxes_overlap(a: tuple, b: tuple, tol: float = 0.004) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 - tol <= bx0 or bx1 - tol <= ax0 or ay1 - tol <= by0 or by1 - tol <= ay0)


def annotation_paper_anchor(fig, ann) -> tuple[float, float]:
    """Return (paper_x, paper_y) of the annotation text box center."""
    fig_w = fig.layout.width or 1240
    fig_h = fig.layout.height or 820
    xref = ann.xref or "x"
    yref = ann.yref or "y"
    if xref == "paper" or xref == "x domain":
        px = float(ann.x)
    else:
        row = 2 if str(yref).endswith("2") else 1
        px = data_to_paper_x(fig, row, float(ann.x))
    if yref == "paper" or yref == "y domain":
        py = float(ann.y)
    else:
        row = 2 if str(yref).endswith("2") else 1
        py = data_to_paper_y(fig, row, float(ann.y))
    # apply arrow offsets (box is drawn at anchor + (ax, ay); ay is screen-down)
    px += (ann.ax or 0) / fig_w
    py -= (ann.ay or 0) / fig_h
    return px, py


def annotation_box(fig, ann) -> tuple[float, float, float, float]:
    fs = (ann.font.size if ann.font else None) or 12
    text = ann.text or ""
    n_lines = text.count("<br>") + 1
    width_px = max(text_width_px(line, fs) for line in text.split("<br>"))
    height_px = n_lines * fs * 1.35 + 10
    fig_w = fig.layout.width or 1240
    fig_h = fig.layout.height or 820
    w, h = width_px / fig_w, height_px / fig_h
    px, py = annotation_paper_anchor(fig, ann)
    # respect xanchor / yanchor when set
    if ann.xanchor == "left":
        x0, x1 = px, px + w
    elif ann.xanchor == "right":
        x0, x1 = px - w, px
    else:
        x0, x1 = px - w / 2, px + w / 2
    if ann.yanchor == "top":
        y1, y0 = py, py - h
    elif ann.yanchor == "bottom":
        y0, y1 = py, py + h
    else:
        y0, y1 = py - h / 2, py + h / 2
    return (x0, y0, x1, y1)


def analyze(fig, label: str) -> None:
    print(f"\n===== {label} =====")
    print(f"figure height={fig.layout.height} width={getattr(fig.layout, 'width', None)}")
    for key in ("xaxis", "xaxis2", "yaxis", "yaxis2"):
        ax = fig.layout[key]
        print(f"{key}: domain={[round(v, 3) for v in ax.domain]} "
              f"range={[round(v, 1) for v in ax.range] if ax.range else None}")

    legend = fig.layout.legend
    print(f"legend: orientation={legend.orientation} x={legend.x} y={legend.y} "
          f"xanchor={legend.xanchor} yanchor={legend.yanchor}")
    lw, lh = (0.16, 0.030) if legend.orientation == "h" else (0.12, 0.06)
    lx, ly = legend.x, legend.y
    if legend.xanchor == "left":
        lx0, lx1 = lx, lx + lw
    elif legend.xanchor == "right":
        lx0, lx1 = lx - lw, lx
    else:
        lx0, lx1 = lx - lw / 2, lx + lw / 2
    if legend.yanchor == "top":
        ly1, ly0 = ly, ly - lh
    elif legend.yanchor == "bottom":
        ly0, ly1 = ly, ly + lh
    else:
        ly0, ly1 = ly - lh / 2, ly + lh / 2
    legend_box = (lx0, ly0, lx1, ly1)
    print(f"legend box (paper): ({lx0:.3f},{ly0:.3f})-({lx1:.3f},{ly1:.3f})")

    boxes = []
    for i, ann in enumerate(fig.layout.annotations or []):
        box = annotation_box(fig, ann)
        px, py = annotation_paper_anchor(fig, ann)
        boxes.append((i, (ann.text or "")[:22], box))
        print(f"ann[{i}] '{ann.text[:30]!r}' anchor=({px:.3f},{py:.3f}) "
              f"box=({box[0]:.3f},{box[1]:.3f})-({box[2]:.3f},{box[3]:.3f}) "
              f"arrow={ann.showarrow}")

    print("--- overlap pairs (annotations vs each other) ---")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            _, ta, ba = boxes[i]
            _, tb, bb = boxes[j]
            if boxes_overlap(ba, bb):
                print(f"  OVERLAP: ann[{i}] '{ta}' <-> ann[{j}] '{tb}'")
    print("--- legend vs annotations ---")
    for i, ta, ba in boxes:
        if boxes_overlap(legend_box, ba):
            print(f"  LEGEND-OVERLAP: ann[{i}] '{ta}'")
    print("--- out-of-bounds annotations / legend ---")
    for i, ta, ba in boxes:
        if ba[0] < -0.01 or ba[1] < -0.01 or ba[2] > 1.01 or ba[3] > 1.01:
            print(f"  OUT-OF-FIGURE: ann[{i}] '{ta}' box={tuple(round(v, 3) for v in ba)}")
    if legend_box[0] < -0.01 or legend_box[1] < -0.01 or legend_box[2] > 1.01 or legend_box[3] > 1.01:
        print(f"  OUT-OF-FIGURE: legend box={tuple(round(v, 3) for v in legend_box)}")

    print("--- annotations overlapping curve pixels (approx) ---")
    # sample every trace's data points, convert to paper, and check containment
    # inside annotation boxes / legend box (expanded by a small tolerance).
    for t in fig.data:
        if t.type != "scatter" or t.x is None or t.y is None:
            continue
        row = 2 if str(getattr(t, "yaxis", "")).endswith("2") else 1
        xs = list(t.x)
        ys = list(t.y)
        for i in range(0, len(xs), 5):
            try:
                px = data_to_paper_x(fig, row, float(xs[i]))
                py = data_to_paper_y(fig, row, float(ys[i]))
            except (TypeError, ValueError):
                continue
            for j, ta, ba in boxes:
                if ba[0] <= px <= ba[2] and ba[1] <= py <= ba[3]:
                    print(f"  CURVE-IN-ANNOTATION: ann[{j}] '{ta}' contains "
                          f"data point (x={xs[i]}, y={ys[i]}) of trace '{t.name}'")
            if legend_box[0] <= px <= legend_box[2] and legend_box[1] <= py <= legend_box[3]:
                print(f"  CURVE-IN-LEGEND: trace '{t.name}' point (x={xs[i]}, y={ys[i]})")


if __name__ == "__main__":
    for cutter, cut in [("c4", 207), ("c1", 315), ("c6", 420)]:
        fig, _, _, _ = run_ai_pipeline(cutter, cut)
        analyze(fig, f"{cutter} cut {cut}")
