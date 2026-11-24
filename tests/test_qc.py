import numpy as np
import pytest

from ecgxai.config import load_config
from ecgxai.data.qc import qc_flags
from ecgxai.data.signals import read_record


@pytest.mark.parametrize(("number", "flags"), [
    (20, {"flat_leads": "I", "plateau_leads": "I"}),
    (21, {"plateau_leads": "II"}),
    (22, {"high_var_leads": "III", "extreme_leads": "III"}),
])
def test_quality_flags_do_not_modify_signal(pipeline_config_path, signal_source, number, flags):
    cfg = load_config(pipeline_config_path)
    signal = read_record(signal_source, f"records100/00000/{number:05d}_lr", cfg)
    before = signal.tobytes()
    report = qc_flags(signal, cfg)
    assert report["any_qc_flag"]
    assert report["max_abs_mv"] == np.abs(signal).max()
    for flag in ("flat_leads", "plateau_leads", "extreme_leads", "high_var_leads"):
        assert report[flag] == flags.get(flag, "")
    assert signal.tobytes() == before


def test_plateau_requires_consecutive_extreme_samples(config_path):
    cfg = load_config(config_path)
    signal = np.tile(np.linspace(-1, 1, cfg.n_samples, dtype=np.float32), (len(cfg.leads), 1))
    signal[0, 10:25] = 0.1
    signal[1, 20:40:2] = 1
    signal[2, 50:60] = -1
    assert qc_flags(signal, cfg)["plateau_leads"] == "III"
