"""End-to-end Phase 1 pipeline: PNG line-art → SVG → TSP-reorder → gcode.

Run this on the output of informative-drawings/test.py to get robot-ready gcode
plus a comparison visualization, all in one shot.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from baseline.svg_to_strokes import load_strokes
from baseline.tsp_solver import solve
from common.motion_model import MotionParams
from common.stroke import default_order_time, total_time
from pipeline.png_to_svg import png_to_svg
from robot.gcode_writer import emit_gcode
from tools.visualize import render_comparison


def fmt_seconds(s: float) -> str:
    if s < 60:
        return f"{s:.1f}s"
    m = int(s // 60)
    return f"{m}m{s - 60 * m:.1f}s"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end: PNG line-art → vtracer SVG → TSP-reorder → gcode + viz",
    )
    parser.add_argument("--png", type=str, required=True,
                        help="Input PNG (typically informative-drawings output)")
    parser.add_argument("--motion-params", type=str, required=True)
    parser.add_argument("--outdir", type=str, required=True,
                        help="Output directory; intermediate SVG + gcode + PNG land here")
    parser.add_argument("--solver", choices=("auto", "or-tools", "greedy"), default="auto")
    parser.add_argument("--time-limit", type=int, default=10)
    parser.add_argument("--samples-per-unit", type=float, default=0.5)
    parser.add_argument("--draw-feed", type=int, default=1800)
    parser.add_argument("--travel-feed", type=int, default=4800)
    parser.add_argument("--vtracer-filter-speckle", type=int, default=4)
    parser.add_argument("--vtracer-color-mode", choices=("binary", "color"), default="binary")
    parser.add_argument("--no-viz", action="store_true",
                        help="Skip the matplotlib comparison render (saves a few seconds)")
    args = parser.parse_args()

    png = Path(args.png)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = png.stem

    svg_path = outdir / f"{stem}.svg"
    gcode_path = outdir / f"{stem}.gcode"
    viz_path = outdir / f"{stem}.compare.png"

    params = MotionParams.load(args.motion_params)

    # 1. PNG → SVG
    print(f"[1/3] vtracer  {png.name} → {svg_path.name}")
    png_to_svg(
        png, svg_path,
        color_mode=args.vtracer_color_mode,
        filter_speckle=args.vtracer_filter_speckle,
    )

    # 2. SVG → strokes → TSP → gcode
    print(f"[2/3] reorder  {svg_path.name}")
    strokes = load_strokes(str(svg_path), samples_per_unit=args.samples_per_unit)
    if not strokes:
        parser.error("No strokes parsed from SVG")

    start_pos = np.zeros(2)
    t_default = default_order_time(strokes, params, start_pos)
    order, dirs = solve(strokes, params, start_pos=start_pos,
                        solver=args.solver, time_limit_s=args.time_limit)
    ordered = [strokes[i] for i in order]
    t_optimized = total_time(ordered, dirs, params, start_pos)
    improvement = 100 * (t_default - t_optimized) / t_default if t_default > 0 else 0.0

    gcode = emit_gcode(ordered, dirs,
                       draw_feed_mm_min=args.draw_feed,
                       travel_feed_mm_min=args.travel_feed,
                       start_pos=start_pos)
    gcode_path.write_text(gcode)

    print(f"        strokes={len(strokes)}  "
          f"{fmt_seconds(t_default)} → {fmt_seconds(t_optimized)}  "
          f"(−{improvement:.1f}%)")
    print(f"        gcode → {gcode_path}")

    # 3. Visualization
    if not args.no_viz:
        print(f"[3/3] viz      {viz_path.name}")
        render_comparison(svg_path, params, viz_path,
                          solver=args.solver, time_limit_s=args.time_limit,
                          samples_per_unit=args.samples_per_unit)

    print("\ndone.")


if __name__ == "__main__":
    main()
