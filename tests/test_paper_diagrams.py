"""Publication figures use the real training architecture and render offline."""

import runpy
import sys
from pathlib import Path

from matplotlib import image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "paper_diagrams.py"


def test_model_measurements():
    diagrams = runpy.run_path(str(SCRIPT))
    model = diagrams["load_model"]()
    assert diagrams["parameter_count"](model) == 3_851_397
    shapes = diagrams["stage_shapes"](model)
    assert shapes == {
        "input": (12, 1000), "stem": (64, 250), "stage1": (64, 250),
        "stage2": (128, 125), "stage3": (256, 63), "stage4": (512, 32),
        "pool": (512, 1), "dropout": (512,), "linear": (5,), "head": (5,),
    }


def test_render_paper_figures(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--out-dir", str(tmp_path)])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert {p.name for p in tmp_path.iterdir()} == {
        "pipeline.png", "data_flow.png", "resnet1d.png", "xai_audit.png",
    }
    for png in tmp_path.iterdir():
        assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        pixels = image.imread(png)
        assert pixels.ndim == 3 and 1600 <= pixels.shape[1] <= 2400
