"""Render the wear-trend figure to PNG for layout inspection (dev helper)."""
from __future__ import annotations

import sys
from pathlib import Path

import plotly.io as pio

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from app import run_ai_pipeline  # noqa: E402

OUT = PROJECT_ROOT / "reports" / "_chart_preview"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for cutter, cut in [("c1", 315), ("c1", 150), ("c4", 207), ("c6", 420)]:
        fig, _, _, _ = run_ai_pipeline(cutter, cut)
        path = OUT / f"{cutter}_cut{cut}.png"
        pio.write_image(fig, path, scale=2, width=1200, height=820)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
