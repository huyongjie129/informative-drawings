"""Thin wrapper around the *real* upstream `pen_action/pen_gcode.py`.

Symmetric counterpart to [sketchnc_wrapper.py](sketchnc_wrapper.py). The
pen pipeline is the more sophisticated of the two upstream motion paths:
it does skeleton/contour extraction + chaikin smoothing + Z lift/drop +
variable feed-rate per segment based on local curvature and stroke thickness.

We do NOT reimplement any of this — we just add upstream on `sys.path` and
call its `generate_official_style_nc` / `extract_centerline_strokes` /
`extract_contour_strokes`. Future upstream changes pull cleanly.

Public entry points (matching sketchnc_wrapper's shape):

1. `extract_ordered_strokes(png, extraction_mode, ...)` — get ordered
   (Stroke, reversed_flag) pairs without writing NC.

2. `run_baseline(png, output_nc, motion_params, ...)` — full upstream
   `generate_official_style_nc` PLUS our motion-model time prediction.

`extraction_mode` ∈ {"centerline", "contour", "auto"} matches upstream.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from common.motion_model import MotionParams
from common.stroke import Stroke


# --- Resolve upstream code on sys.path -------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = REPO_ROOT / "Painting-Robot" / "my-art-style-app"

if not UPSTREAM.is_dir():
    raise ImportError(
        f"Upstream code not found at {UPSTREAM}. "
        "Expected: Painting-Robot/my-art-style-app/utils/pen_action/pen_gcode.py"
    )

_str_upstream = str(UPSTREAM)
if _str_upstream not in sys.path:
    sys.path.insert(0, _str_upstream)

from utils.pen_action import pen_gcode             # type: ignore  # noqa: E402


# --- Defaults that mirror upstream `generate_official_style_nc` ------------

DEFAULTS_PEN = dict(
    contrast=1.05,
    brightness=1.00,
    threshold=180,
    invert=False,
    x_min=-70.0, x_max=70.0,
    y_min=180.0, y_max=250.0,
    start_x=150.0, start_y=150.0, start_z=0.0,
    init_x=0.0, init_y=200.0,
    lift_z=-23.0, drop_z=-31.0,
    draw_feed=15.0, travel_feed=30.0,
    extraction_mode="centerline",
    retrieval_mode="list",
    simplify_epsilon=1.0,
    min_contour_area_px=6.0, min_contour_len_px=5.0,
    min_path_len_px=5.0, min_points=2,
    median_ksize=3, close_ksize=2, min_cc_area=6,
    use_path_reorder=True,
    use_erode_thin=True,
    erode_ksize=2, erode_iterations=1,
    prune_spurs_px=2,
    merge_gap_mm=1.6, merge_angle_deg=75.0,
    shared_endpoint_tol_mm=0.25,
    min_stroke_len_mm=1.0,
    pen_down_dwell_s=0.12,
    smooth_resample_step_mm=0.8,
    smoothing_passes=1, smoothing_cut_ratio=0.2, smoothing_min_step_mm=0.15,
    min_draw_feed_scale=0.6,
    corner_slow_angle_deg=35.0, corner_full_slow_angle_deg=110.0,
    use_thickness_speed=False,
    end_z=-30.0,
)


# --- Stroke conversion -----------------------------------------------------

def _upstream_stroke_to_local(stroke_dict: Dict[str, Any]) -> Stroke:
    """Upstream pen stroke: {"points": [(x,y),...], "closed": bool, ...}."""
    pts = stroke_dict["points"]
    return Stroke(np.array(pts, dtype=np.float64))


# --- Time prediction (pen-mode specifics) ----------------------------------

def _predicted_time_pen(ordered_pairs: List[Tuple[Dict[str, Any], bool]],
                        params: MotionParams,
                        start_pt: Tuple[float, float],
                        *,
                        z_lift_drop_distance_mm: float = 8.0,
                        pen_down_dwell_s: float = 0.12) -> Dict[str, float]:
    """Compute predicted total time for a pen-mode NC trajectory.

    Components per stroke:
      - travel XY to first point (pen up, at travel_feed)
      - Z drop (8mm at travel_feed)
      - pen-down dwell
      - draw segments (at variable feed; for prediction we assume mean draw_feed)
      - Z lift (8mm at travel_feed)
    """
    # Pen mode doesn't use the "trapezoidal" branch as much as laser does
    # because dwells dominate and pen up/down is per-stroke not per-segment.
    # We use a simple linear model based on params (v_draw, v_travel) which
    # the calibration step should have produced by mapping F→mm/s.
    v_draw = params.v_draw
    v_travel = params.v_travel

    pos = np.array(start_pt, dtype=np.float64)
    xy_travel = 0.0
    z_travel = 0.0
    draw = 0.0
    dwell = 0.0

    for stroke_dict, reverse in ordered_pairs:
        pts = stroke_dict["points"][:]
        if reverse:
            pts = list(reversed(pts))
        first = np.array(pts[0], dtype=np.float64)

        # XY travel to first point
        xy_travel += float(np.linalg.norm(first - pos)) / v_travel
        # Z drop (lift_z -> drop_z, 8mm)
        z_travel += z_lift_drop_distance_mm / v_travel
        # Dwell
        dwell += pen_down_dwell_s
        # Draw all segments
        for a, b in zip(pts[:-1], pts[1:]):
            draw += float(np.linalg.norm(np.array(b) - np.array(a))) / v_draw
        # Z lift
        z_travel += z_lift_drop_distance_mm / v_travel
        pos = np.array(pts[-1], dtype=np.float64)

    total = xy_travel + z_travel + draw + dwell
    return {
        "predicted_xy_travel_s": xy_travel,
        "predicted_z_travel_s": z_travel,
        "predicted_draw_s": draw,
        "predicted_dwell_s": dwell,
        "predicted_total_s": total,
    }


# --- Public entry points ---------------------------------------------------

def extract_ordered_strokes(
    png_path: str | Path,
    extraction_mode: str = "centerline",
    *,
    overrides: Dict[str, Any] | None = None,
) -> Tuple[List[Stroke], List[bool], Dict[str, Any]]:
    """Run upstream pen pipeline up to (and including) reorder; return strokes.

    `extraction_mode` ∈ {"centerline", "contour", "auto"}. `overrides` lets
    you change any of the upstream parameters (defaults in DEFAULTS_PEN).
    """
    from PIL import Image

    params = dict(DEFAULTS_PEN)
    params["extraction_mode"] = extraction_mode
    if overrides:
        params.update(overrides)

    img = Image.open(str(png_path))
    img = pen_gcode.adjust_contrast_brightness(
        img, params["contrast"], params["brightness"]
    )

    mode = params["extraction_mode"].lower()
    if mode == "auto":
        mode = "centerline" if params["use_erode_thin"] else "contour"

    t0 = time.perf_counter()
    if mode == "centerline":
        strokes_raw = pen_gcode.extract_centerline_strokes(
            img=img,
            x_range=(params["x_min"], params["x_max"]),
            y_range=(params["y_min"], params["y_max"]),
            threshold=params["threshold"],
            invert=params["invert"],
            simplify_epsilon=params["simplify_epsilon"],
            min_path_len_px=params["min_path_len_px"],
            min_points=params["min_points"],
            median_ksize=params["median_ksize"],
            close_ksize=params["close_ksize"],
            min_cc_area=params["min_cc_area"],
            erode_ksize=params["erode_ksize"],
            erode_iterations=params["erode_iterations"],
            prune_spurs_px=params["prune_spurs_px"],
        )
    else:
        strokes_raw = pen_gcode.extract_contour_strokes(
            img=img,
            x_range=(params["x_min"], params["x_max"]),
            y_range=(params["y_min"], params["y_max"]),
            threshold=params["threshold"],
            invert=params["invert"],
            retrieval_mode=params["retrieval_mode"],
            simplify_epsilon=params["simplify_epsilon"],
            min_contour_area_px=params["min_contour_area_px"],
            min_contour_len_px=params["min_contour_len_px"],
            min_points=params["min_points"],
            median_ksize=params["median_ksize"],
            close_ksize=params["close_ksize"],
            min_cc_area=params["min_cc_area"],
            use_erode_thin=params["use_erode_thin"],
            erode_ksize=params["erode_ksize"],
            erode_iterations=params["erode_iterations"],
        )

    strokes_raw = pen_gcode.merge_nearby_strokes(
        strokes_raw,
        gap_tol_mm=params["merge_gap_mm"],
        angle_tol_deg=params["merge_angle_deg"],
        shared_endpoint_tol_mm=params["shared_endpoint_tol_mm"],
    )
    strokes_raw = pen_gcode.filter_short_strokes(
        strokes_raw, min_stroke_len_mm=params["min_stroke_len_mm"]
    )
    strokes_raw = pen_gcode.smooth_strokes_geometry(
        strokes_raw,
        resample_step_mm=params["smooth_resample_step_mm"],
        smoothing_passes=params["smoothing_passes"],
        smoothing_cut_ratio=params["smoothing_cut_ratio"],
        smoothing_min_step_mm=params["smoothing_min_step_mm"],
    )

    if params["use_path_reorder"]:
        ordered_pairs = pen_gcode.greedy_reorder_strokes(
            strokes_raw, start_pt=(params["init_x"], params["init_y"])
        )
    else:
        ordered_pairs = [(s, False) for s in strokes_raw]
    solver_wall = time.perf_counter() - t0

    strokes_local = [_upstream_stroke_to_local(s) for s, _ in ordered_pairs]
    flags = [bool(rev) for _, rev in ordered_pairs]

    info = {
        "mode": mode,
        "n_raw_segments": len(strokes_raw),
        "n_ordered": len(strokes_local),
        "solver_wall_s": solver_wall,
    }
    return strokes_local, flags, info


def run_baseline(
    png_path: str | Path,
    output_nc: str | Path,
    motion_params: MotionParams,
    *,
    extraction_mode: str = "centerline",
    overrides: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run upstream `generate_official_style_nc` AND compute predicted time.

    `overrides` is passed to generate_official_style_nc (and also reflected
    into the prediction model so the timing model uses the same parameters).
    """
    params = dict(DEFAULTS_PEN)
    params["extraction_mode"] = extraction_mode
    if overrides:
        params.update(overrides)

    # Run real upstream generator → real NC file
    pen_gcode.generate_official_style_nc(
        input_image=str(png_path),
        output_nc=str(output_nc),
        **params,
    )

    # Re-extract strokes for our metrics (parameters identical to upstream)
    strokes, flags, info = extract_ordered_strokes(
        png_path, extraction_mode=params["extraction_mode"], overrides=overrides
    )

    # Compute upstream-style metrics by hand (tool-up distance, path length)
    cur = np.array([params["init_x"], params["init_y"]], dtype=np.float64)
    tool_up = 0.0
    path_len = 0.0
    for s, rev in zip(strokes, flags):
        s = s.reversed() if rev else s
        tool_up += float(np.linalg.norm(s.start - cur))
        path_len += s.arc_length()
        cur = s.end

    # Predicted time
    z_dist = abs(params["lift_z"] - params["drop_z"])
    ordered_for_pred = [
        ({"points": [tuple(p) for p in (s.reversed() if r else s).points]}, False)
        for s, r in zip(strokes, flags)
    ]
    pred = _predicted_time_pen(
        ordered_for_pred, motion_params,
        start_pt=(params["init_x"], params["init_y"]),
        z_lift_drop_distance_mm=z_dist,
        pen_down_dwell_s=params["pen_down_dwell_s"],
    )

    return {
        **info,
        "tool_up_distance": tool_up,
        "path_length": path_len,
        "total": tool_up + path_len,
        "strokes": len(strokes),
        **pred,
        "output_nc": str(output_nc),
    }
