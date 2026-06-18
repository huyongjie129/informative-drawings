"""Tests for the laser-mode gcode writer."""

from __future__ import annotations

import numpy as np
import pytest

from common.stroke import Stroke
from robot.laser_gcode_writer import DEFAULT_LASER_POWER, emit_laser_gcode


def _strokes():
    return [
        Stroke([[0, 0], [5, 0]]),
        Stroke([[10, 10], [15, 10], [15, 15]]),
    ]


class TestLaserGcodeWriter:
    def test_header_and_footer_present(self):
        gcode = emit_laser_gcode(_strokes(), [False, False])
        assert "G21" in gcode
        assert "G90" in gcode
        assert gcode.strip().endswith("M2 ; program end")

    def test_default_power_emitted(self):
        gcode = emit_laser_gcode(_strokes(), [False, False])
        assert f"M21 P{DEFAULT_LASER_POWER}" in gcode

    def test_per_stroke_power(self):
        gcode = emit_laser_gcode(_strokes(), [False, False], powers=[100, 200])
        assert "M21 P100" in gcode
        assert "M21 P200" in gcode

    def test_power_clamp(self):
        with pytest.raises(ValueError):
            emit_laser_gcode(_strokes(), [False, False], powers=[300, 0])

    def test_laser_on_off_pairing(self):
        gcode = emit_laser_gcode(_strokes(), [False, False])
        n_on = gcode.count("M3 ; laser on")
        # final safety M5 + per-stroke M5 ⇒ at least N+1 offs; ons == N
        assert n_on == 2

    def test_reversed_stroke(self):
        s = Stroke([[10, 0], [0, 0]])
        gcode_fwd = emit_laser_gcode([s], [False])
        gcode_rev = emit_laser_gcode([s], [True])
        # forward draws to (0,0); reversed draws to (10,0)
        assert "G1 X0.0000 Y0.0000" in gcode_fwd
        assert "G1 X10.0000 Y0.0000" in gcode_rev

    def test_no_redundant_power_set(self):
        """If two consecutive strokes share the same power, only emit M21 once before each laser-on cycle."""
        gcode = emit_laser_gcode(_strokes(), [False, False],
                                  powers=[150, 150])
        assert gcode.count("M21 P150") == 1

    def test_strokes_directions_length_mismatch(self):
        with pytest.raises(ValueError):
            emit_laser_gcode(_strokes(), [False])

    def test_start_pos_avoids_initial_travel(self):
        """If start_pos coincides with first stroke start, no G0 needed for it."""
        gcode = emit_laser_gcode(
            [Stroke([[5, 5], [10, 5]])], [False],
            start_pos=np.array([5.0, 5.0]),
        )
        # The first G0 we'd see should NOT be to (5,5) — it should jump straight to laser-on
        # We approximate this by counting G0 lines: only home_after emits one final G0
        n_g0 = gcode.count("G0 ")
        assert n_g0 == 1  # only the home G0
