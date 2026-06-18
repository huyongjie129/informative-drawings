"""Tests for the pen-mode gcode writer."""

from __future__ import annotations

import numpy as np
import pytest

from common.stroke import Stroke
from robot.pen_gcode_writer import emit_pen_gcode, DEFAULT_DROP_Z, DEFAULT_LIFT_Z


def _strokes():
    return [
        Stroke([[0, 200], [5, 200]]),
        Stroke([[10, 210], [15, 210], [15, 215]]),
    ]


class TestPenGcode:
    def test_header_and_footer(self):
        gcode = emit_pen_gcode(_strokes(), [False, False])
        assert "G90" in gcode
        assert gcode.strip().endswith("M2 ; Program end")

    def test_no_m3_m5_m21(self):
        """Pen mode must NOT use M3/M5/M21 (those are laser-only)."""
        gcode = emit_pen_gcode(_strokes(), [False, False])
        assert "M3" not in gcode
        assert "M5" not in gcode
        assert "M21" not in gcode

    def test_z_lift_drop_per_stroke(self):
        gcode = emit_pen_gcode(_strokes(), [False, False])
        n_drops = gcode.count(f"Z{DEFAULT_DROP_Z:.2f}")
        n_lifts = gcode.count(f"Z{DEFAULT_LIFT_Z:.2f}")
        # one drop per stroke; one lift per stroke
        assert n_drops == 2
        assert n_lifts == 2

    def test_pen_down_dwell(self):
        gcode = emit_pen_gcode(_strokes(), [False, False], pen_down_dwell_s=0.15)
        assert "G4 S0.15" in gcode
        # one dwell per stroke
        assert gcode.count("G4 S0.15") == 2

    def test_no_dwell_when_zero(self):
        gcode = emit_pen_gcode(_strokes(), [False, False], pen_down_dwell_s=0.0)
        # Initial G4 S1's stay, but no per-stroke G4 S0.00
        assert "G4 S0.00" not in gcode

    def test_per_segment_feed_scales(self):
        s = Stroke([[0, 200], [5, 200], [10, 200]])
        # feed scale applies to G1 of points[1:] — index 1 and 2
        scales = [1.0, 0.5, 1.0]
        gcode = emit_pen_gcode([s], [False], per_stroke_feed_scales=[scales],
                                draw_feed=20.0)
        assert "F10.00" in gcode  # 20.0 * 0.5 corner-slow
        assert "F20.00" in gcode  # 20.0 * 1.0 normal

    def test_feed_scales_length_check(self):
        s = Stroke([[0, 200], [5, 200], [10, 200]])
        with pytest.raises(ValueError):
            emit_pen_gcode([s], [False], per_stroke_feed_scales=[[1.0, 0.5]])

    def test_reversed_stroke(self):
        s = Stroke([[10, 200], [0, 200]])
        gcode = emit_pen_gcode([s], [True])
        # reversed: first point becomes [0, 200], drawn-to becomes [10, 200]
        # check the draw G1 (after Z drop) goes to Y200.00 X10.00
        lines = gcode.splitlines()
        # Find the line index just after a drop_z
        drop_idx = next(i for i, l in enumerate(lines) if f"Z{DEFAULT_DROP_Z:.2f}" in l)
        # Next non-dwell line should be the drawing move
        for line in lines[drop_idx + 1:]:
            if line.startswith("G4"):
                continue
            assert "Y200.00 X10.00" in line
            break

    def test_strokes_directions_mismatch(self):
        with pytest.raises(ValueError):
            emit_pen_gcode(_strokes(), [False])
