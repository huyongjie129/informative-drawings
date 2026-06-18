"""Thin wrapper around the *real* upstream `sketchnc.py` + `path_planner_fast.py`.

The upstream code lives in `Painting-Robot/my-art-style-app/utils/` (copied
verbatim from the production server `10.1.28.18`). We do NOT reimplement it —
we add that directory to `sys.path` and import the modules as-is, so future
upstream changes can be pulled cleanly without merging.

What this wrapper provides:

1. `run_baseline(png_path, output_nc, ...)`: run the full `generate_gcode`
   pipeline (binarize → extract horizontal segments → KDTree+local 2-opt /
   OR-Tools / greedy / raw) on a PNG, write NC, and return metrics measured
   by upstream `compute_metrics` PLUS our own predicted laser drawing time
   using the calibrated MotionParams.

2. `extract_ordered_strokes(png_path, method, ...)`: run only the path
   pipeline, return ordered (Stroke, reversed) pairs in our local format,
   suitable for handing into our Phase 2 evaluation / visualization tools
   without going through gcode.

3. Method choices match upstream:
   - `"raw"`: no optimization, scan order
   - `"greedy"`: nearest-neighbour endpoint
   - `"local2opt"`: KDTree initialization + candidate-list 2-opt (upstream default)
   - `"ortools"`: full TSP via OR-Tools + DP orientation choice
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from common.motion_model import MotionParams, draw_time, travel_time
from common.stroke import Stroke


# --- Resolve upstream code on sys.path -------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = REPO_ROOT / "Painting-Robot" / "my-art-style-app"

if not UPSTREAM.is_dir():
    raise ImportError(
        f"Upstream code not found at {UPSTREAM}. "
        "Expected: Painting-Robot/my-art-style-app/utils/{laser_action/sketchnc.py, path_planner_fast.py}"
    )

_str_upstream = str(UPSTREAM)
if _str_upstream not in sys.path:
    sys.path.insert(0, _str_upstream)

# Now imports work because `utils` is a package under UPSTREAM
from utils.laser_action import sketchnc                     # type: ignore  # noqa: E402
from utils import path_planner_fast as path_planner         # type: ignore  # noqa: E402

# Make sure sketchnc sees the same path_planner (its own import may have failed
# when imported standalone). Patch in if missing.
if getattr(sketchnc, "path_planner", None) is None:
    sketchnc.path_planner = path_planner


# --- Conversion helpers ----------------------------------------------------

def _upstream_stroke_to_local(stroke_dict: Dict[str, Any], reversed_flag: bool) -> Tuple[Stroke, bool]:
    """Upstream uses {"points": [(x,y), ...], "row": int}; convert to Stroke."""
    pts = stroke_dict["points"]
    return Stroke(np.array(pts, dtype=np.float64)), bool(reversed_flag)


def _our_predicted_time(ordered: List[Tuple[Stroke, bool]],
                        params: MotionParams,
                        start_pt: Tuple[float, float]) -> Dict[str, float]:
    """Compute predicted laser drawing time decomposition using our motion model.

    Treats every stroke transition as a laser ON/OFF toggle (per upstream
    `write_stroke_to_gcode`, which writes M3 before each stroke and M5 after).
    """
    pos = np.array(start_pt, dtype=np.float64)
    draw_s = 0.0
    travel_s = 0.0
    toggle_s = 0.0

    for stroke, reverse in ordered:
        s = stroke.reversed() if reverse else stroke
        # pen-up travel to stroke start
        d = float(np.linalg.norm(s.start - pos))
        travel_s += float(travel_time(d, params)) - params.t_pen_toggle  # exclude default toggle
        # laser ON/OFF per stroke
        toggle_s += params.t_pen_toggle  # reuse field as laser toggle time
        # drawing
        draw_s += float(draw_time(s.arc_length(), params))
        pos = s.end

    total = draw_s + travel_s + toggle_s
    return {
        "predicted_draw_s": draw_s,
        "predicted_travel_s": travel_s,
        "predicted_toggle_s": toggle_s,
        "predicted_total_s": total,
    }


# --- Public entry points ---------------------------------------------------

def extract_ordered_strokes(
    png_path: str | Path,
    method: str = "local2opt",
    *,
    contrast: float = 1.2,
    brightness: float = 1.2,
    threshold: int = 100,
    use_sierra: bool = False,
    x_min: float = -36.0, x_max: float = 36.0,
    y_min: float = 172.0, y_max: float = 250.0,
    x_init: float = 0.0, y_init: float = 200.0,
    line_spacing: float = 0.2,
    min_segment_mm: float = 0.0,
    merge_gap_px: int = 4,
    ortools_time_limit: int = 8,
) -> Tuple[List[Stroke], List[bool], Dict[str, Any]]:
    """Run the upstream stroke pipeline; return our-format strokes + directions.

    `method` may be: "raw" | "greedy" | "local2opt" | "ortools".

    Returns (strokes, reversed_flags, info_dict). info_dict includes scale,
    n_raw_segments, n_ordered, and the wall-time of the optimizer.
    """
    from PIL import Image

    img = Image.open(str(png_path))
    img = sketchnc.adjust_contrast_brightness(img, contrast, brightness)
    if use_sierra:
        bw = sketchnc.sierra_lite_dithering(img, threshold)
    else:
        bw = sketchnc.threshold_binarize(img, threshold)

    raw_segments, scale = sketchnc.extract_horizontal_segments(
        img=bw,
        x_range=(x_min, x_max),
        y_range=(y_min, y_max),
        line_spacing=line_spacing,
        min_segment_mm=min_segment_mm,
        merge_gap_px=merge_gap_px,
    )

    t0 = time.perf_counter()
    if method == "raw":
        ordered_pairs = [(seg, False) for seg in raw_segments]
    elif method == "greedy":
        ordered_pairs = sketchnc.greedy_reorder_strokes(raw_segments, start_pt=(x_init, y_init))
    elif method in ("local2opt", "ortools"):
        ordered_pairs = sketchnc.reorder_strokes_for_laser(
            strokes=raw_segments,
            start_pt=(x_init, y_init),
            method=method,
            ortools_time_limit=ortools_time_limit,
        )
    else:
        raise ValueError(f"unknown method: {method}")
    solver_wall = time.perf_counter() - t0

    strokes: List[Stroke] = []
    flags: List[bool] = []
    for seg_dict, rev in ordered_pairs:
        s, r = _upstream_stroke_to_local(seg_dict, rev)
        strokes.append(s)
        flags.append(r)

    info = {
        "scale": float(scale),
        "n_raw_segments": len(raw_segments),
        "n_ordered": len(strokes),
        "solver_wall_s": solver_wall,
        "method": method,
    }
    return strokes, flags, info


def run_baseline(
    png_path: str | Path,
    output_nc: str | Path,
    motion_params: MotionParams,
    *,
    method: str = "local2opt",
    x_init: float = 0.0, y_init: float = 200.0,
    **generate_gcode_kwargs,
) -> Dict[str, Any]:
    """Run the upstream `generate_gcode` AND compute our predicted time.

    Use this when you want both (a) the real NC file you can drop into the
    production pipeline, and (b) our motion-model-derived time estimate for
    fair comparison with the Phase 2 neural stroke generator.
    """
    # Map method to upstream flags
    use_path_optimization = method not in ("raw",)
    if method == "ortools":
        # path_planner picks the method via its own reorder_strokes(method=...)
        # which sketchnc calls; we override below by patching the call site.
        # Simplest: call generate_gcode with use_path_optimization=True and
        # rely on default local2opt; then for ortools, manually call our
        # extract_ordered_strokes(...). But user wants the NC file too — so
        # we do it the long way for ortools.
        pass

    if method in ("raw", "greedy", "ortools"):
        # Build strokes + NC manually so we can hit those non-default methods
        strokes, flags, info = extract_ordered_strokes(
            png_path, method=method,
            x_init=x_init, y_init=y_init,
            **{k: v for k, v in generate_gcode_kwargs.items()
               if k in ("contrast", "brightness", "threshold", "use_sierra",
                        "x_min", "x_max", "y_min", "y_max",
                        "line_spacing", "min_segment_mm", "merge_gap_px",
                        "ortools_time_limit")},
        )
        # Emit via our laser_gcode_writer
        from robot.laser_gcode_writer import emit_laser_gcode
        gcode = emit_laser_gcode(
            strokes, flags,
            draw_feed=generate_gcode_kwargs.get("feed_rate", 18.0),
            travel_feed=generate_gcode_kwargs.get("travel_rate", 50.0),
            start_pos=np.array([x_init, y_init]),
        )
        Path(output_nc).write_text(gcode)
    else:
        # method == local2opt: use upstream's full generate_gcode directly
        sketchnc.generate_gcode(
            input_image=str(png_path),
            output_nc=str(output_nc),
            x_init=x_init, y_init=y_init,
            **generate_gcode_kwargs,
        )
        # Also extract strokes for metrics
        strokes, flags, info = extract_ordered_strokes(
            png_path, method="local2opt",
            x_init=x_init, y_init=y_init,
            **{k: v for k, v in generate_gcode_kwargs.items()
               if k in ("contrast", "brightness", "threshold", "use_sierra",
                        "x_min", "x_max", "y_min", "y_max",
                        "line_spacing", "min_segment_mm", "merge_gap_px",
                        "ortools_time_limit")},
        )

    # Upstream metrics (tool_up_distance, path_length, strokes, total)
    upstream_ordered = [
        ({"points": [tuple(p) for p in (s.reversed() if r else s).points]}, False)
        for s, r in zip(strokes, flags)
    ]
    upstream_metrics = path_planner.compute_metrics(
        upstream_ordered, start_pt=(x_init, y_init), include_path_length=True,
    )

    # Our predicted time using calibrated motion model
    our_pred = _our_predicted_time(list(zip(strokes, flags)), motion_params,
                                   start_pt=(x_init, y_init))

    return {**info, **upstream_metrics, **our_pred, "output_nc": str(output_nc)}
