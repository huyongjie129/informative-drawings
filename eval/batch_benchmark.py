"""Batch benchmark: run baseline TSP optimization over a directory of SVGs.

Writes a CSV row per SVG (file, n_strokes, t_default, t_optimized, % improvement,
travel %, etc.) and prints aggregate statistics. This is the Phase 1 deliverable
that quantifies the size of the speedup over a realistic image distribution
before we commit to building the Phase 2 ML system.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from baseline.svg_to_strokes import load_strokes
from baseline.tsp_solver import solve
from common.motion_model import MotionParams
from common.stroke import Stroke, default_order_time, total_time


CSV_FIELDS = [
    "file",
    "n_strokes",
    "arc_length_mm",
    "t_default_s",
    "t_optimized_s",
    "improvement_pct",
    "travel_default_s",
    "travel_optimized_s",
    "travel_savings_pct",
    "solver_wall_s",
]


def _travel_only(strokes: list[Stroke],
                 order: list[int],
                 directions: list[bool],
                 params: MotionParams,
                 start_pos: np.ndarray) -> float:
    """Pen-up travel time alone (excludes draw time and pen toggles)."""
    ordered = [strokes[i] for i in order]
    total = total_time(ordered, directions, params, start_pos)
    draw_t = sum(s.draw_time(params) for s in ordered)
    pen_toggles = len(ordered) * params.t_pen_toggle
    return max(0.0, total - draw_t - pen_toggles)


def benchmark_one(svg_path: Path,
                  params: MotionParams,
                  solver: str,
                  time_limit_s: int,
                  samples_per_unit: float) -> dict | None:
    """Returns a CSV-ready dict, or None if the SVG has no usable strokes."""
    try:
        strokes = load_strokes(str(svg_path), samples_per_unit=samples_per_unit)
    except Exception as e:
        print(f"[skip] {svg_path.name}: parse error: {e}")
        return None
    if not strokes:
        print(f"[skip] {svg_path.name}: no strokes")
        return None

    start_pos = np.zeros(2)

    default_order = list(range(len(strokes)))
    default_dirs = [False] * len(strokes)
    t_default = default_order_time(strokes, params, start_pos)
    travel_default = _travel_only(strokes, default_order, default_dirs, params, start_pos)

    t0 = time.perf_counter()
    order, dirs = solve(strokes, params, start_pos=start_pos,
                        solver=solver, time_limit_s=time_limit_s)
    solver_wall = time.perf_counter() - t0

    ordered = [strokes[i] for i in order]
    t_optimized = total_time(ordered, dirs, params, start_pos)
    travel_opt = _travel_only(strokes, order, dirs, params, start_pos)

    return {
        "file": svg_path.name,
        "n_strokes": len(strokes),
        "arc_length_mm": float(sum(s.arc_length() for s in strokes)),
        "t_default_s": t_default,
        "t_optimized_s": t_optimized,
        "improvement_pct": 100 * (t_default - t_optimized) / t_default if t_default > 0 else 0.0,
        "travel_default_s": travel_default,
        "travel_optimized_s": travel_opt,
        "travel_savings_pct": 100 * (travel_default - travel_opt) / max(travel_default, 1e-9),
        "solver_wall_s": solver_wall,
    }


def aggregate(rows: list[dict]) -> dict:
    """Aggregate statistics across the benchmark suite."""
    if not rows:
        return {}
    total_default = sum(r["t_default_s"] for r in rows)
    total_opt = sum(r["t_optimized_s"] for r in rows)
    return {
        "n_files": len(rows),
        "total_strokes": sum(r["n_strokes"] for r in rows),
        "total_default_min": total_default / 60.0,
        "total_optimized_min": total_opt / 60.0,
        "weighted_improvement_pct": 100 * (total_default - total_opt) / total_default if total_default > 0 else 0.0,
        "mean_improvement_pct": float(np.mean([r["improvement_pct"] for r in rows])),
        "median_improvement_pct": float(np.median([r["improvement_pct"] for r in rows])),
        "mean_travel_savings_pct": float(np.mean([r["travel_savings_pct"] for r in rows])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch TSP-reorder benchmark over a directory of SVGs")
    parser.add_argument("--svg-dir", type=str, required=True,
                        help="Directory containing SVG files")
    parser.add_argument("--motion-params", type=str, required=True)
    parser.add_argument("--output-csv", type=str, required=True,
                        help="Output CSV path with per-file results")
    parser.add_argument("--glob", type=str, default="*.svg",
                        help="Filename glob (default: *.svg)")
    parser.add_argument("--solver", choices=("auto", "or-tools", "greedy"), default="auto")
    parser.add_argument("--time-limit", type=int, default=10)
    parser.add_argument("--samples-per-unit", type=float, default=0.5)
    args = parser.parse_args()

    svg_dir = Path(args.svg_dir)
    files = sorted(svg_dir.glob(args.glob))
    if not files:
        parser.error(f"No files matching {args.glob} in {svg_dir}")

    params = MotionParams.load(args.motion_params)

    rows: list[dict] = []
    for f in files:
        print(f"... {f.name}", end=" ", flush=True)
        row = benchmark_one(f, params, args.solver, args.time_limit, args.samples_per_unit)
        if row is None:
            print("[skip]")
            continue
        print(f"{row['n_strokes']:4d} strokes  "
              f"{row['t_default_s']:6.1f}s → {row['t_optimized_s']:6.1f}s  "
              f"(−{row['improvement_pct']:5.1f}%)")
        rows.append(row)

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"\nCSV → {out_csv}")
    agg = aggregate(rows)
    if agg:
        print("\nAggregate:")
        for k, v in agg.items():
            if isinstance(v, float):
                print(f"  {k:30s} {v:.2f}")
            else:
                print(f"  {k:30s} {v}")


if __name__ == "__main__":
    main()
