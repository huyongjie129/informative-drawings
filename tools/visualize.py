"""Visualize stroke ordering: default vs TSP-optimized side by side.

For each subplot:
  - Pen-down strokes are drawn as solid lines colored by their order in the
    sequence (viridis: dark = drawn first, bright = drawn last).
  - Pen-up travel moves are drawn as thin dashed gray segments connecting
    consecutive strokes.
  - Stroke endpoints are marked with small dots; direction arrow on stroke 0.
  - The origin (start_pos) is marked with a red 'X'.

Used both as a CLI (against an SVG file) and importable for notebooks/tests.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.collections import LineCollection

from baseline.svg_to_strokes import load_strokes
from baseline.tsp_solver import solve
from common.motion_model import MotionParams
from common.stroke import Stroke, default_order_time, total_time


def _segments_from_stroke(stroke: Stroke) -> np.ndarray:
    """Return (M, 2, 2) segment array suitable for LineCollection."""
    pts = stroke.points
    return np.stack([pts[:-1], pts[1:]], axis=1)


def draw_ordering(ax,
                  strokes: Sequence[Stroke],
                  order: Sequence[int],
                  directions: Sequence[bool],
                  start_pos: np.ndarray,
                  title: str,
                  show_travel: bool = True,
                  show_endpoints: bool = True) -> None:
    """Render one ordering onto the given matplotlib axis."""
    n = len(order)
    if n == 0:
        ax.set_title(title + " (empty)")
        return

    cmap = cm.get_cmap("viridis")

    pen_up_segs = []
    pos = np.asarray(start_pos, dtype=np.float64)

    for draw_idx, (stroke_idx, reverse) in enumerate(zip(order, directions)):
        s = strokes[stroke_idx].reversed() if reverse else strokes[stroke_idx]
        color = cmap(draw_idx / max(1, n - 1))

        # pen-up move (from current position to stroke start)
        if not np.allclose(s.start, pos):
            pen_up_segs.append([pos.copy(), s.start.copy()])

        # the stroke itself
        segs = _segments_from_stroke(s)
        ax.add_collection(LineCollection(segs, colors=[color], linewidths=1.5))

        if show_endpoints:
            ax.plot(s.start[0], s.start[1], 'o', color=color, markersize=3)

        pos = s.end

    if show_travel and pen_up_segs:
        ax.add_collection(LineCollection(
            np.array(pen_up_segs),
            colors=[(0.5, 0.5, 0.5, 0.5)],
            linewidths=0.6,
            linestyles="--",
        ))

    # origin marker
    ax.plot(start_pos[0], start_pos[1], 'rx', markersize=10, mew=2, label="start")

    ax.set_aspect("equal")
    ax.invert_yaxis()  # SVG / image convention: y down
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.2)


def render_comparison(svg_path: str | Path,
                      params: MotionParams,
                      output_path: str | Path,
                      solver: str = "auto",
                      time_limit_s: int = 10,
                      samples_per_unit: float = 0.5) -> dict:
    """Render a side-by-side default vs optimized comparison PNG.

    Returns a small summary dict with totals (for logging).
    """
    strokes = load_strokes(str(svg_path), samples_per_unit=samples_per_unit)
    if not strokes:
        raise ValueError(f"No strokes parsed from {svg_path}")

    start_pos = np.zeros(2)

    default_order = list(range(len(strokes)))
    default_dirs = [False] * len(strokes)
    t_default = default_order_time(strokes, params, start_pos)

    order, dirs = solve(strokes, params, start_pos=start_pos,
                        solver=solver, time_limit_s=time_limit_s)
    ordered = [strokes[i] for i in order]
    t_optimized = total_time(ordered, dirs, params, start_pos)

    improvement_pct = 100 * (t_default - t_optimized) / t_default if t_default > 0 else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    draw_ordering(axes[0], strokes, default_order, default_dirs, start_pos,
                  f"default order  ({t_default:.1f}s)")
    draw_ordering(axes[1], strokes, order, dirs, start_pos,
                  f"TSP optimized  ({t_optimized:.1f}s,  −{improvement_pct:.1f}%)")

    fig.suptitle(f"{Path(svg_path).name}   |   {len(strokes)} strokes", fontsize=12)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)

    return {
        "n_strokes": len(strokes),
        "t_default_s": t_default,
        "t_optimized_s": t_optimized,
        "improvement_pct": improvement_pct,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize default vs optimized stroke ordering")
    parser.add_argument("--svg", type=str, required=True)
    parser.add_argument("--motion-params", type=str, required=True)
    parser.add_argument("--output", type=str, default=None,
                        help="Output PNG path (default: <svg>.compare.png)")
    parser.add_argument("--solver", choices=("auto", "or-tools", "greedy"), default="auto")
    parser.add_argument("--time-limit", type=int, default=10)
    parser.add_argument("--samples-per-unit", type=float, default=0.5)
    args = parser.parse_args()

    svg_path = Path(args.svg)
    output_path = Path(args.output) if args.output else svg_path.with_suffix(".compare.png")
    params = MotionParams.load(args.motion_params)

    summary = render_comparison(
        svg_path, params, output_path,
        solver=args.solver, time_limit_s=args.time_limit,
        samples_per_unit=args.samples_per_unit,
    )
    print(f"Comparison → {output_path}")
    print(f"  strokes:    {summary['n_strokes']}")
    print(f"  default:    {summary['t_default_s']:.1f}s")
    print(f"  optimized:  {summary['t_optimized_s']:.1f}s  (−{summary['improvement_pct']:.1f}%)")


if __name__ == "__main__":
    main()
