from datetime import datetime

import pytest

from ecgxai.artifacts import RunPaths, create_run, new_run_name, open_run
from ecgxai.io_utils import atomic_write_bytes


def test_run_paths_and_collision(tmp_path):
    name = new_run_name("ResNet1D", datetime(2026, 11, 25, 3, 4, 5))
    assert name == "20261125-030405_resnet1d"
    run = create_run(tmp_path / "runs", name)
    root = tmp_path / "runs" / name
    assert run.root == root
    assert open_run(root) == run
    paths = {
        run.resolved_config: "config.yaml",
        run.best_checkpoint: "checkpoints/best.pt", run.last_checkpoint: "checkpoints/last.pt",
        run.history: "history.csv", run.thresholds: "thresholds.json",
        run.predictions("val"): "predictions/val.csv", run.metrics("test"): "metrics/test.json",
        run.attribution("val", 954, "MI"): "attributions/val/00954_MI.npy",
        run.attribution_index("train"): "attributions/train/index.csv",
        run.figure("ecg-954"): "figures/ecg-954.png",
        run.occlusion_report("test"): "xai_verification/test_occlusion.csv",
        run.occlusion_summary("val"): "xai_verification/val_summary.json",
    }
    for path, relative in paths.items():
        assert path == root / relative
        assert path.parent.is_dir()
    for kind in ("errors", "subgroups", "review_cases", "summary"):
        suffix = "json" if kind == "summary" else "csv"
        assert run.error_analysis("val", kind) == root / f"error_analysis/val_{kind}.{suffix}"
    atomic_write_bytes(run.resolved_config, b"first run")
    with pytest.raises(FileExistsError) as collision:
        create_run(root.parent, name)
    assert str(root) in str(collision.value)
    assert run.resolved_config.read_bytes() == b"first run"


@pytest.mark.parametrize(
    "name",
    ["", "ABC", "../escape", "bad/name", ".hidden", "a" * 65, "nul", "con.v2", "com1", "lpt9.x", "run."],
)
def test_run_and_figure_names(tmp_path, name):
    with pytest.raises(ValueError):
        create_run(tmp_path, name)
    with pytest.raises(ValueError):
        RunPaths(tmp_path).figure(name)
    assert not list(tmp_path.iterdir())


def test_open_and_path_access_leave_existing_directory_untouched(tmp_path):
    root = tmp_path / "resnet"
    root.mkdir()
    assert open_run(root).attribution("val", 954, "MI") == root / "attributions/val/00954_MI.npy"
    assert not list(root.iterdir())


def test_open_run_from_inside_the_run(tmp_path, monkeypatch):
    root = tmp_path / "resnet"
    root.mkdir()
    monkeypatch.chdir(root)
    assert open_run(".") == open_run(root)


def test_create_run_anchors_relative_output_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = create_run("runs", "first")
    monkeypatch.chdir(run.root)
    assert run.root == tmp_path.resolve() / "runs/first"
    assert run.best_checkpoint.is_absolute()


def test_missing_run_names_stage(tmp_path):
    with pytest.raises(FileNotFoundError, match="stage 05"):
        open_run(tmp_path / "missing")


@pytest.mark.parametrize(("method", "args"), [
    ("predictions", ("../train",)), ("metrics", ("dev",)), ("attribution_index", ("dev",)),
    ("occlusion_report", ("dev",)), ("occlusion_summary", ("dev",)), ("error_analysis", ("dev", "errors")),
    ("error_analysis", ("train", "../escape")), ("attribution", ("dev", 1, "MI")),
    ("attribution", ("val", True, "MI")), ("attribution", ("test", 0, "MI")),
    ("attribution", ("val", 1.1, "MI")), ("attribution", ("val", 1, "../MI")),
])
def test_invalid_artifact_components(tmp_path, method, args):
    with pytest.raises(ValueError):
        getattr(RunPaths(tmp_path), method)(*args)
