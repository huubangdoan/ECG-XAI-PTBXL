"""Drive the viewer through its public Streamlit entry point."""

from pathlib import Path

import pytest
from test_app_viewer import build_toy_run

from ecgxai.app import viewer
from ecgxai.artifacts import RunPaths

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_select_plot_and_zoom(tmp_path, monkeypatch):
    run, config = build_toy_run(tmp_path)
    monkeypatch.setenv("ECGXAI_RUN_DIR", str(run))
    monkeypatch.setenv("ECGXAI_DATA_CONFIG", str(config))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception and not at.error and len(at.dataframe) == 2
    assert at.dataframe[1].value.iloc[-1]["Status"] == "confirmed by occlusion"
    at.toggle[0].set_value(True).run()
    assert not at.exception and not at.error
    at.selectbox(key="target_class").set_value("STTC")
    at.slider[0].set_value((2.0, 4.0)).run()
    assert not at.exception and not at.error
    assert at.dataframe[1].value.iloc[3]["Status"] == "not confirmed"
    at.selectbox(key="class_filter").set_value("MI")
    at.selectbox(key="status_filter").set_value("FP").run()
    assert at.selectbox(key="ecg_id").options == ["101"]
    at.selectbox(key="split").set_value("test").run()
    assert not at.exception and not at.error and at.selectbox(key="ecg_id").options == ["201"]
    assert set(at.dataframe[1].value["Status"]) == {"not confirmed"}


def test_reload_picks_up_predictions_and_refreshes_heatmap(tmp_path, monkeypatch):
    root, config = build_toy_run(tmp_path)
    monkeypatch.setenv("ECGXAI_RUN_DIR", str(root))
    monkeypatch.setenv("ECGXAI_DATA_CONFIG", str(config))
    predictions = RunPaths(root).predictions("test")
    pending = predictions.rename(tmp_path / "pending.csv")
    calls = []
    attribution = viewer.attribution

    def observe(run, split, ecg_id, cls):
        calls.append((split, ecg_id, cls))
        return attribution(run, split, ecg_id, cls)

    monkeypatch.setattr(viewer, "attribution", observe)
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.toggle[0].set_value(True).run()
    assert not at.exception and not at.error and calls == [("val", 101, "NORM")]
    pending.rename(predictions)
    at.selectbox(key="split").set_value("test").run()
    assert not at.exception and str(predictions) in at.error[0].value
    reload_button, = [button for button in at.sidebar.button if button.label == "Reload run"]
    reload_button.click().run()
    assert not at.exception and not at.error and at.selectbox(key="ecg_id").options == ["201", "202"]
    at.selectbox(key="split").set_value("val").run()
    at.toggle[0].set_value(True).run()
    assert not at.exception and not at.error and calls.count(("val", 101, "NORM")) == 2


def test_missing_run(tmp_path, monkeypatch):
    path = tmp_path / "missing"
    monkeypatch.setenv("ECGXAI_RUN_DIR", str(path))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception and str(path) in at.error[0].value
    assert all(cmd in at.error[0].value for cmd in ("05_train.py", "06_evaluate.py"))
