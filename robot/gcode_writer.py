"""Emit gcode for an ordered list of strokes — DEPRECATED.

⚠️ **此文件最初基于双重错误假设**：(1) 用了 M3/M5 当 pen up/down 信号，
   但线上**激光模式**才用 M3/M5（关激光，非笔）；(2) 线上**真正的 pen 模式**
   用 Z 轴 lift/drop 而不是 M3/M5。所以这个文件既不对应 laser 也不对应 pen。

请改用：
- [laser_gcode_writer.py](laser_gcode_writer.py)：对应 sketchnc/lasermove 的激光 NC dialect
- [pen_gcode_writer.py](pen_gcode_writer.py)：对应 pen_gcode.py 的笔 NC dialect（Z lift/drop + 变 F + dwell）

本文件保留仅用于一处场景：vtracer + 简单"M3/M5 当 pen 控制"的实验性 PoC——
但**不能上真机**（真机不认这个 dialect）。
"""

from __future__ import annotations

from io import StringIO

import numpy as np

from common.stroke import Stroke


def emit_gcode(strokes: list[Stroke],
               directions: list[bool],
               draw_feed_mm_min: int = 1800,
               travel_feed_mm_min: int = 4800,
               start_pos: np.ndarray | None = None) -> str:
    """Serialize strokes to a gcode string.

    Feed rates are in mm/min (standard gcode units), independent of the motion
    model used for time estimation.
    """
    if len(strokes) != len(directions):
        raise ValueError("strokes and directions must have the same length")

    buf = StringIO()
    buf.write("; draw_robot Phase 1 baseline output\n")
    buf.write(f"; {len(strokes)} strokes\n")
    buf.write("G21 ; mm\n")
    buf.write("G90 ; absolute\n")
    buf.write(f"F{travel_feed_mm_min}\n")
    buf.write("M5 ; pen up\n")

    pos = np.zeros(2) if start_pos is None else np.asarray(start_pos, dtype=np.float64)

    for stroke_idx, (stroke, reverse) in enumerate(zip(strokes, directions)):
        s = stroke.reversed() if reverse else stroke
        # Travel to start of stroke (pen up).
        if not np.allclose(s.start, pos):
            buf.write(f"G0 X{s.start[0]:.4f} Y{s.start[1]:.4f}\n")
        buf.write("M3 ; pen down\n")
        buf.write(f"F{draw_feed_mm_min}\n")
        # Draw each subsequent point.
        for pt in s.points[1:]:
            buf.write(f"G1 X{pt[0]:.4f} Y{pt[1]:.4f}\n")
        buf.write("M5 ; pen up\n")
        buf.write(f"F{travel_feed_mm_min}\n")
        pos = s.end

    buf.write("G0 X0 Y0 ; return home\n")
    return buf.getvalue()
