"""Emit laser-mode gcode for the UltraArm P340 + 激光头 pipeline.

This matches the convention used by `sketchnc.py` on the remote server:

    G21         ; mm
    G90         ; absolute coords
    G0 X.. Y..  ; rapid travel to first stroke start (laser OFF)
    M21 P{pwr}  ; set laser power (0–255)
    M3          ; laser ON
    G1 X.. Y..  ; draw at controlled feedrate
    ...
    M5          ; laser OFF
    G0 X.. Y..  ; travel to next stroke
    ...
    M5          ; final OFF (safety)
    M21 P0      ; zero power
    M2          ; program end

Per-stroke laser power is supported (default fixed at 253, matching the current
line). When the neural stroke generator later emits per-stroke power values,
pass them via the `powers` argument to get tone-modulated drawings.

The feed rate units (`feed_rate` numeric) follow standard gcode (mm/min). Note
that the live `sketchnc.py` uses `feed_rate=18.0` without an explicit unit
comment — Phase 0 calibration must confirm whether that is mm/s or mm/min on
the actual ultraArmP340 firmware (see swirling-petting-crayon.md §Verification).
"""

from __future__ import annotations

from io import StringIO

import numpy as np

from common.stroke import Stroke


DEFAULT_LASER_POWER = 253          # matches sketchnc.py
DEFAULT_DRAW_FEED = 18             # matches sketchnc.py (unit TBD by calibration)
DEFAULT_TRAVEL_FEED = 4800         # rapid; same gcode unit as draw feed


def emit_laser_gcode(strokes: list[Stroke],
                     directions: list[bool],
                     powers: list[int] | None = None,
                     draw_feed: float = DEFAULT_DRAW_FEED,
                     travel_feed: float = DEFAULT_TRAVEL_FEED,
                     start_pos: np.ndarray | None = None,
                     home_after: bool = True,
                     header_comment: str = "") -> str:
    """Serialize strokes to a laser-mode gcode string.

    Parameters
    ----------
    strokes, directions : list[Stroke], list[bool]
        Drawing order + per-stroke direction (False = forward, True = reversed).
    powers : list[int] | None
        Per-stroke laser power 0–255. None = use DEFAULT_LASER_POWER for all.
    draw_feed, travel_feed : float
        Feed rates in the gcode's unit (typically mm/min for standard gcode,
        but sketchnc uses 18 with ambiguous unit — calibrate first).
    start_pos : np.ndarray | None
        Initial XY position; None = origin.
    home_after : bool
        If True, append a "G0 X0 Y0" at the end.
    header_comment : str
        Free-form comment line(s) inserted at the top after the standard
        ";" prefix.
    """
    n = len(strokes)
    if len(directions) != n:
        raise ValueError("strokes and directions must have the same length")
    if powers is None:
        powers = [DEFAULT_LASER_POWER] * n
    if len(powers) != n:
        raise ValueError("powers must match strokes length")
    if any(not (0 <= p <= 255) for p in powers):
        raise ValueError("powers must be in [0, 255]")

    buf = StringIO()
    buf.write("; draw_robot laser gcode\n")
    if header_comment:
        for line in header_comment.splitlines():
            buf.write(f"; {line}\n")
    buf.write(f"; {n} strokes\n")
    buf.write("G21 ; mm\n")
    buf.write("G90 ; absolute\n")
    buf.write("M5 ; laser off (safety init)\n")
    buf.write("M21 P0 ; zero power\n")

    pos = np.zeros(2) if start_pos is None else np.asarray(start_pos, dtype=np.float64)
    current_power: int | None = None

    for stroke, reverse, power in zip(strokes, directions, powers):
        s = stroke.reversed() if reverse else stroke

        # Travel (laser stays OFF; emitted at top, and after each stroke)
        if not np.allclose(s.start, pos):
            buf.write(f"G0 X{s.start[0]:.4f} Y{s.start[1]:.4f} F{travel_feed:g}\n")

        # Set power before turning the laser on (matches sketchnc ordering)
        if power != current_power:
            buf.write(f"M21 P{power} ; laser power\n")
            current_power = power
        buf.write("M3 ; laser on\n")

        # Draw each subsequent vertex at the draw feed rate
        for pt in s.points[1:]:
            buf.write(f"G1 X{pt[0]:.4f} Y{pt[1]:.4f} F{draw_feed:g}\n")

        buf.write("M5 ; laser off\n")
        pos = s.end

    if home_after:
        buf.write(f"G0 X0 Y0 F{travel_feed:g}\n")

    buf.write("M5 ; final laser off\n")
    buf.write("M21 P0 ; zero power\n")
    buf.write("M2 ; program end\n")
    return buf.getvalue()
