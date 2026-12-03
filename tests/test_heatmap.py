"""ECG attribution heatmaps render with the documented axes, limits and colorbar."""

from io import BytesIO

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from ecgxai.config import LEADS
from ecgxai.visualization.heatmap import MIN_COLOR_LIMIT, plot_ecg_attribution

FS, N_SAMPLES = 100, 1000


def _signal() -> np.ndarray:
    time = np.arange(N_SAMPLES) / FS
    return np.sin(2 * np.pi * time[None, :] + np.arange(len(LEADS))[:, None]) / 2


def test_attribution_mode_axes_limits_and_colorbar():
    attribution = np.random.default_rng(1).normal(size=(len(LEADS), N_SAMPLES))
    figure = plot_ecg_attribution(_signal(), attribution, fs=FS, leads=LEADS, title="ECG 1", percentile=95)
    assert isinstance(figure.canvas, FigureCanvasAgg)
    assert len(figure.axes) == len(LEADS) + 1
    limit = np.percentile(np.abs(attribution), 95)
    for axis, lead in zip(figure.axes[:len(LEADS)], LEADS, strict=True):
        assert axis.get_ylabel() == lead
        (image,) = axis.get_images()
        assert image.get_cmap().name == "RdBu_r"
        assert image.get_clim() == pytest.approx((-limit, limit))
        (line,) = axis.get_lines()
        assert line.get_color() == "black"
        assert line.get_xdata()[-1] == pytest.approx((N_SAMPLES - 1) / FS)
    colorbar = figure.axes[-1]
    assert not colorbar.get_lines() and colorbar not in figure.axes[:len(LEADS)]
    assert figure.axes[len(LEADS) - 1].get_xlabel() == "Time (s)"
    assert figure.get_suptitle() == "ECG 1"
    stream = BytesIO()
    figure.savefig(stream, format="png")
    assert stream.getvalue().startswith(b"\x89PNG")


def test_each_axis_draws_its_own_lead():
    """Axis i shows lead i's signal and attribution in time order, labelled with lead i's name."""
    percentile = 40.0
    ramp = np.sin(np.linspace(0, 3 * np.pi, N_SAMPLES))
    signal = np.arange(len(LEADS))[:, None] + ramp[None, :]
    attribution = np.arange(1, len(LEADS) + 1)[:, None] * np.linspace(-1, 2, N_SAMPLES)[None, :]
    limit = np.percentile(np.abs(attribution), percentile)
    assert not np.isclose(limit, np.percentile(attribution, percentile))  # the data needs the abs
    figure = plot_ecg_attribution(signal, attribution, fs=FS, leads=LEADS, percentile=percentile)
    for i, axis in enumerate(figure.axes[:len(LEADS)]):
        (image,) = axis.get_images()
        np.testing.assert_array_equal(np.asarray(image.get_array()), attribution[i][None, :])
        (line,) = axis.get_lines()
        np.testing.assert_array_equal(line.get_ydata(), signal[i])
        np.testing.assert_array_equal(line.get_xdata(), np.arange(N_SAMPLES) / FS)
        assert axis.get_ylabel() == LEADS[i]
        assert image.get_clim() == pytest.approx((-limit, limit), rel=1e-12)


def test_heatmap_extent_spans_the_samples_in_seconds():
    """Each image covers sample centres 0 .. n-1 seconds +- half a sample and the lead's padded y-range."""
    signal = _signal()
    signal[3] = 0.25  # a flat lead takes the fixed 0.1 pad
    attribution = np.random.default_rng(4).normal(size=signal.shape)
    figure = plot_ecg_attribution(signal, attribution, fs=FS, leads=LEADS)
    for row, axis in enumerate(figure.axes[:len(LEADS)]):
        low, high = float(signal[row].min()), float(signal[row].max())
        pad = 0.1 * (high - low) if high > low else 0.1
        expected = (-0.5 / FS, (N_SAMPLES - 1) / FS + 0.5 / FS, low - pad, high + pad)
        (image,) = axis.get_images()
        assert tuple(image.get_extent()) == pytest.approx(expected, rel=0, abs=1e-12), LEADS[row]
    assert figure.axes[3].get_images()[0].get_extent()[2:] == pytest.approx((0.15, 0.35), rel=0, abs=1e-12)


def test_signal_only_mode_has_no_image_or_colorbar():
    figure = plot_ecg_attribution(_signal(), fs=FS, leads=LEADS)
    assert len(figure.axes) == len(LEADS)
    assert all(not axis.get_images() for axis in figure.axes)
    assert figure.axes[0].get_xlim() == pytest.approx((0, (N_SAMPLES - 1) / FS))


def test_zero_attribution_uses_minimum_limit_and_time_range_sets_xlim():
    figure = plot_ecg_attribution(_signal(), np.zeros((len(LEADS), N_SAMPLES)), fs=FS, leads=LEADS,
                                  time_range=(1.0, 3.5))
    for axis in figure.axes[:len(LEADS)]:
        assert axis.get_images()[0].get_clim() == (-MIN_COLOR_LIMIT, MIN_COLOR_LIMIT)
        assert axis.get_xlim() == pytest.approx((1.0, 3.5))


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="attribution"):
        plot_ecg_attribution(_signal(), np.zeros((len(LEADS), N_SAMPLES - 1)), fs=FS, leads=LEADS)
    with pytest.raises(ValueError, match="signal_mv"):
        plot_ecg_attribution(_signal()[:11], fs=FS, leads=LEADS)
    with pytest.raises(ValueError, match="percentile"):
        plot_ecg_attribution(_signal(), np.ones((len(LEADS), N_SAMPLES)), fs=FS, leads=LEADS, percentile=0)
