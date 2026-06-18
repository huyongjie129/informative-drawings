"""Tests for the sketchnc wrapper.

These tests are skipped if upstream Painting-Robot/ code or heavy deps
(shapely, scipy, ortools) are not available in the local environment — so
they're safe to run in CI even without those deps installed.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest


def _has_upstream_and_deps() -> bool:
    upstream = (Path(__file__).resolve().parent.parent
                / "Painting-Robot" / "my-art-style-app")
    if not (upstream / "utils" / "laser_action" / "sketchnc.py").exists():
        return False
    for mod in ("PIL", "shapely", "scipy", "svgpathtools"):
        if importlib.util.find_spec(mod) is None:
            return False
    return True


pytestmark = pytest.mark.skipif(
    not _has_upstream_and_deps(),
    reason="upstream Painting-Robot or one of its deps missing",
)


def _make_test_png(path: Path, size: int = 100) -> None:
    """Create a tiny binary PNG with a few black horizontal stripes for testing."""
    from PIL import Image
    img = Image.new("L", (size, size), 255)
    pixels = img.load()
    # 5 horizontal black bars at different rows
    for y in (10, 30, 50, 70, 90):
        for x in range(20, 80):
            pixels[x, y] = 0
    img.save(path)


@pytest.fixture
def sample_png(tmp_path):
    p = tmp_path / "bars.png"
    _make_test_png(p)
    return p


@pytest.fixture
def motion_params():
    from common.motion_model import MotionParams
    return MotionParams(v_draw=18.0, v_travel=50.0, accel=200.0, t_pen_toggle=0.05)


class TestExtract:
    def test_raw_extraction_returns_strokes(self, sample_png):
        from baseline.sketchnc_wrapper import extract_ordered_strokes
        strokes, flags, info = extract_ordered_strokes(sample_png, method="raw")
        assert len(strokes) > 0
        assert len(strokes) == len(flags)
        assert info["method"] == "raw"
        assert info["n_raw_segments"] == info["n_ordered"]

    def test_greedy_returns_strokes(self, sample_png):
        from baseline.sketchnc_wrapper import extract_ordered_strokes
        strokes, flags, info = extract_ordered_strokes(sample_png, method="greedy")
        assert len(strokes) > 0
        assert info["method"] == "greedy"

    def test_unknown_method_raises(self, sample_png):
        from baseline.sketchnc_wrapper import extract_ordered_strokes
        with pytest.raises(ValueError):
            extract_ordered_strokes(sample_png, method="bogus")


class TestEndToEnd:
    def test_raw_baseline_writes_nc_and_metrics(self, sample_png, motion_params, tmp_path):
        from baseline.sketchnc_wrapper import run_baseline
        out_nc = tmp_path / "out.nc"
        result = run_baseline(sample_png, out_nc, motion_params, method="raw")
        assert out_nc.exists()
        assert result["n_ordered"] > 0
        assert "tool_up_distance" in result
        assert "predicted_total_s" in result
        # raw vs greedy: raw should have >= tool_up_distance than greedy
