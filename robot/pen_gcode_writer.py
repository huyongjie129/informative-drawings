"""Emit pen-mode gcode for the UltraArm P340 + 笔架 pipeline.

Mirrors the dialect produced by [Painting-Robot/.../pen_action/pen_gcode.py],
specifically `write_stroke_official_style` + `generate_official_style_nc`:

    G90               ; absolute
    G4 S1             ; settle
    G1 X.. Y.. Z..    ; rapid travel (start_x/start_y/start_z) at travel feed
    G4 S1
    G1 Y.. X.. F30    ; travel to init point
    ; --- per stroke ---
    G1 Y.. X.. F30    ; rapid travel to first stroke point (pen still up)
    G1 Z<drop_z> F30  ; lower pen
    G4 S0.12          ; pen-down dwell (settle)
    G1 Y.. X.. F<fs>  ; draw segments, fs varies with corner/thickness
    G1 Z<lift_z> F30  ; lift pen
    ; --- end ---
    G1 Z<end_z> F30
    M2 ; Program end

There's deliberately **no M3/M5/M21** — pen mode uses Z height to engage/disengage.
There's also no laser_power; instead the line feed-rate is modulated per segment
to convey "tone" (slower = darker, when drawing with felt pens).

The F values follow the upstream convention of being a 0-100 percentage that
ultraArmP340 firmware maps to a physical speed internally. The Phase 0
calibration produces a (F → mm/s) table; emit-time we just write the F number.

Per-stroke pen-down dwell defaults to 0.12 s (matches pen_gcode default).
"""

from __future__ import annotations

from io import StringIO
from typing import Sequence

import numpy as np

from common.stroke import Stroke


DEFAULT_DRAW_FEED = 15            # matches pen_gcode demo
DEFAULT_TRAVEL_FEED = 30          # matches pen_gcode demo
DEFAULT_LIFT_Z = -23.0            # mm
DEFAULT_DROP_Z = -31.0            # mm  (8mm pen lift/drop)
DEFAULT_PEN_DOWN_DWELL = 0.12     # s
DEFAULT_START_X = 150.0
DEFAULT_START_Y = 150.0
DEFAULT_START_Z = 0.0
DEFAULT_INIT_X = 0.0
DEFAULT_INIT_Y = 200.0
DEFAULT_END_Z = -30.0


def emit_pen_gcode(strokes: Sequence[Stroke],
                   directions: Sequence[bool],
                   *,
                   per_stroke_feed_scales: Sequence[Sequence[float]] | None = None,
                   draw_feed: float = DEFAULT_DRAW_FEED,
                   travel_feed: float = DEFAULT_TRAVEL_FEED,
                   lift_z: float = DEFAULT_LIFT_Z,
                   drop_z: float = DEFAULT_DROP_Z,
                   pen_down_dwell_s: float = DEFAULT_PEN_DOWN_DWELL,
                   start_x: float = DEFAULT_START_X,
                   start_y: float = DEFAULT_START_Y,
                   start_z: float = DEFAULT_START_Z,
                   init_x: float = DEFAULT_INIT_X,
                   init_y: float = DEFAULT_INIT_Y,
                   end_z: float = DEFAULT_END_Z,
                   header_comment: str = "") -> str:
    """Serialize strokes to a pen-mode gcode string.

    Parameters
    ----------
    strokes, directions : ordered drawing sequence + per-stroke reverse flag.
    per_stroke_feed_scales : optional list-of-lists. If provided, must have
        len == len(strokes) and per-stroke list length == len(stroke.points).
        Each value is a multiplier ∈ (0,1] applied to draw_feed for that
        segment (slow corners / thick lines). If None, all draw at draw_feed.
    Other geometric defaults mirror pen_gcode.py.
    """
    n = len(strokes)
    if len(directions) != n:
        raise ValueError("strokes and directions must have the same length")
    if per_stroke_feed_scales is not None and len(per_stroke_feed_scales) != n:
        raise ValueError("per_stroke_feed_scales must match strokes length")

    buf = StringIO()
    buf.write("; draw_robot pen-mode gcode\n")
    if header_comment:
        for line in header_comment.splitlines():
            buf.write(f"; {line}\n")
    buf.write(f"; {n} strokes\n")
    buf.write("G90\n")
    buf.write("G4 S1\n")
    buf.write(f"G1 X{start_x:.2f} Y{start_y:.2f} Z{start_z:.2f} F{travel_feed:.2f}\n")
    buf.write("G4 S1\n")
    buf.write(f"G1 Y{init_y:.2f} X{init_x:.2f} F{travel_feed:.2f}\n")

    pos = np.array([init_x, init_y], dtype=np.float64)

    for stroke_idx, (stroke, reverse) in enumerate(zip(strokes, directions)):
        s = stroke.reversed() if reverse else stroke
        scales = (per_stroke_feed_scales[stroke_idx]
                  if per_stroke_feed_scales is not None else None)
        if scales is not None and len(scales) != len(s.points):
            raise ValueError(
                f"feed_scales[{stroke_idx}] length {len(scales)} != "
                f"stroke points {len(s.points)}"
            )

        # Travel to first stroke point (pen still up at lift_z)
        first = s.points[0]
        buf.write(f"G1 Y{first[1]:.2f} X{first[0]:.2f} F{travel_feed:.2f}\n")
        # Lower pen
        buf.write(f"G1 Z{drop_z:.2f} F{travel_feed:.2f}\n")
        if pen_down_dwell_s > 0:
            buf.write(f"G4 S{pen_down_dwell_s:.2f}\n")
        # Draw subsequent points
        for i, pt in enumerate(s.points[1:], start=1):
            if scales is not None:
                feed = draw_feed * float(scales[i])
            else:
                feed = draw_feed
            buf.write(f"G1 Y{pt[1]:.2f} X{pt[0]:.2f} F{feed:.2f}\n")
        # Lift pen
        buf.write(f"G1 Z{lift_z:.2f} F{travel_feed:.2f}\n")
        pos = s.end

    # Final: lift higher (end_z) and program end
    buf.write(f"G1 Z{end_z:.2f} F{travel_feed:.2f}\n")
    buf.write("M2 ; Program end\n")
    return buf.getvalue()
