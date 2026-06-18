"""Convert a PNG line-art image to SVG via vtracer.

`vtracer` is a Rust raster-to-vector tracer with Python bindings; see
https://github.com/visioncortex/vtracer. We only need its "binary" mode for
line-art input (single color), which produces fewer/cleaner paths than the
full color mode.

Used as the bridge between informative-drawings output and our Phase 1 baseline.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def png_to_svg(input_png: str | Path,
               output_svg: str | Path,
               color_mode: str = "binary",
               filter_speckle: int = 4,
               corner_threshold: int = 60,
               length_threshold: float = 4.0,
               splice_threshold: int = 45,
               path_precision: int = 3) -> Path:
    """Run vtracer to convert a PNG to SVG.

    Defaults are tuned for line-art (binary mode, light speckle filter, smooth
    curves). For colored input use color_mode="color".

    Parameters mirror vtracer's CLI; see the upstream docs for tuning advice.
    Raises ImportError if vtracer is not installed.
    """
    try:
        import vtracer
    except ImportError as e:
        raise ImportError(
            "vtracer Python package is required; install with `pip install vtracer`"
        ) from e

    input_png = Path(input_png)
    output_svg = Path(output_svg)
    output_svg.parent.mkdir(parents=True, exist_ok=True)

    vtracer.convert_image_to_svg_py(
        str(input_png),
        str(output_svg),
        colormode=color_mode,
        hierarchical="cutout" if color_mode == "color" else "stacked",
        mode="spline",
        filter_speckle=filter_speckle,
        corner_threshold=corner_threshold,
        length_threshold=length_threshold,
        splice_threshold=splice_threshold,
        path_precision=path_precision,
    )
    return output_svg


def main() -> None:
    parser = argparse.ArgumentParser(description="PNG line-art → SVG via vtracer")
    parser.add_argument("--input", type=str, required=True, help="Input PNG path")
    parser.add_argument("--output", type=str, required=True, help="Output SVG path")
    parser.add_argument("--color-mode", choices=("binary", "color"), default="binary")
    parser.add_argument("--filter-speckle", type=int, default=4)
    parser.add_argument("--corner-threshold", type=int, default=60)
    parser.add_argument("--length-threshold", type=float, default=4.0)
    parser.add_argument("--splice-threshold", type=int, default=45)
    parser.add_argument("--path-precision", type=int, default=3)
    args = parser.parse_args()

    out = png_to_svg(
        args.input, args.output,
        color_mode=args.color_mode,
        filter_speckle=args.filter_speckle,
        corner_threshold=args.corner_threshold,
        length_threshold=args.length_threshold,
        splice_threshold=args.splice_threshold,
        path_precision=args.path_precision,
    )
    print(f"SVG → {out}")


if __name__ == "__main__":
    main()
