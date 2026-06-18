"""Tests for the pen_gcode wrapper.

Skipped automatically if upstream Painting-Robot/ or one of its deps (cv2,
PIL) is missing — same pattern as test_sketchnc_wrapper.py.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest


def _has_upstream_and_deps() -> bool:
    upstream = (Path(__file__).resolve().parent.parent
                / "Painting-Robot" / "my-art-style-app")
    if not (upstream / "utils" / "pen_action" / "pen_gcode.py").exists():
        return False
    for mod in ("PIL", "cv2", "numpy"):
        if importlib.util.find_spec(mod) is None:
            return False
    return True


pytestmark = pytest.mark.skipif(
    not _has_upstream_and_deps(),
    reason="upstream Painting-Robot or one of its deps missing",
)


def _make_test_png(path: Path, size: int = 100) -> None:
    """Create a tiny binary PNG with a thick black shape so skeletonization has something to chew on."""
    from PIL import Image, ImageDraw
    img = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(img)
    # one diagonal thick line + one horizontal line
    draw.line((10, 50, 90, 50), fill=0, width=6)
    draw.line((50, 10, 50, 90), fill=0, width=6)
    img.save(path)


@pytest.fixture
def sample_png(tmp_path):
    p = tmp_path / "cross.png"
    _make_test_png(p)
    return p


@pytest.fixture
def motion_params():
    from common.motion_model import MotionParams
    # NOTE: v_draw / v_travel here are placeholder physical mm/s values. Real
    # values come from Phase 0 calibration that maps F→mm/s.
    return MotionParams(v_draw=10.0, v_travel=30.0, accel=200.0, t_pen_toggle=0.0)


class TestPenExtract:
    def test_centerline_returns_strokes(self, sample_png):
        from baseline.pen_gcode_wrapper import extract_ordered_strokes
        strokes, flags, info = extract_ordered_strokes(
            sample_png, extraction_mode="centerline"
        )
        assert len(strokes) > 0
        assert len(strokes) == len(flags)
        assert info["mode"] == "centerline"

    def test_contour_returns_strokes(self, sample_png):
        from baseline.pen_gcode_wrapper import extract_ordered_strokes
        strokes, flags, info = extract_ordered_strokes(
            sample_png, extraction_mode="contour"
        )
        assert info["mode"] == "contour"


class TestPenBaseline:
    def test_run_baseline_writes_nc_and_metrics(self, sample_png, motion_params, tmp_path):
        from baseline.pen_gcode_wrapper import run_baseline
        out_nc = tmp_path / "pen.nc"
        result = run_baseline(sample_png, out_nc, motion_params)
        assert out_nc.exists()
        content = out_nc.read_text()
        # Pen NC must NOT contain M3/M5/M21 (that's laser dialect)
        assert "M3" not in content
        assert "M5" not in content
        assert "M21" not in content
        # Must contain Z height changes
        assert " Z" in content
        # Sanity checks on metrics
        assert "tool_up_distance" in result
        assert "predicted_total_s" in result
        assert result["predicted_total_s"] > 0
