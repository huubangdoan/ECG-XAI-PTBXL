"""Draw a 12-lead ECG in millivolts with an optional attribution heatmap behind each lead."""

from collections.abc import Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

CMAP = "RdBu_r"
MIN_COLOR_LIMIT = 1e-12


def color_limit(attribution: np.ndarray, percentile: float) -> float:
    """Return the symmetric color limit: the percentile of |attribution| over all leads, at least 1e-12."""
    value = float(np.percentile(np.abs(attribution), percentile))
    return value if value > 0 else MIN_COLOR_LIMIT


def plot_ecg_attribution(
    signal_mv: np.ndarray, attribution: np.ndarray | None = None, *, fs: int, leads: Sequence[str],
    title: str | None = None, percentile: float = 99.0, time_range: tuple[float, float] | None = None,
) -> Figure:
    """Plot one axis per lead with time in seconds and the waveform in black.

    With an attribution of the same (leads, samples) shape, each axis gets an RdBu_r background image
    with limits +-v and the figure gets one shared colorbar axis. The figure uses the Agg canvas and is
    never shown; save it with ``Figure.savefig``.
    """
    signal = np.asarray(signal_mv, dtype=np.float64)
    if signal.ndim != 2 or signal.shape[0] != len(leads) or signal.shape[1] == 0:
        raise ValueError(f"signal_mv: expected shape ({len(leads)}, samples)")
    if attribution is not None:
        attribution = np.asarray(attribution, dtype=np.float64)
        if attribution.shape != signal.shape:
            raise ValueError(f"attribution: expected shape {signal.shape}, got {attribution.shape}")
    if type(fs) is not int or fs <= 0:
        raise ValueError("fs: expected a positive integer")
    if not 0 < percentile <= 100:
        raise ValueError("percentile: expected a value in (0, 100]")

    n_samples = signal.shape[1]
    time = np.arange(n_samples) / fs
    xlim = (float(time[0]), float(time[-1])) if time_range is None else tuple(map(float, time_range))
    figure = Figure(figsize=(14, 1.1 * len(leads) + 1), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(leads), 1, sharex=True, squeeze=False)[:, 0]
    limit = color_limit(attribution, percentile) if attribution is not None else None
    image = None
    for row, (axis, lead) in enumerate(zip(axes, leads, strict=True)):
        low, high = float(signal[row].min()), float(signal[row].max())
        pad = 0.1 * (high - low) if high > low else 0.1
        low, high = low - pad, high + pad
        if attribution is not None:
            image = axis.imshow(
                attribution[row][None, :], aspect="auto", cmap=CMAP, vmin=-limit, vmax=limit,
                extent=(time[0] - 0.5 / fs, time[-1] + 0.5 / fs, low, high), interpolation="nearest",
                zorder=0,
            )
        axis.plot(time, signal[row], color="black", linewidth=0.8, zorder=1)
        axis.set_ylim(low, high)
        axis.set_ylabel(lead, rotation=0, ha="right", va="center")
    axes[-1].set_xlabel("Time (s)")
    figure.supylabel("Amplitude (mV)")
    axes[-1].set_xlim(*xlim)
    if image is not None:
        figure.colorbar(image, ax=list(axes), label="Attribution", fraction=0.02, pad=0.01)
    if title is not None:
        figure.suptitle(title)
    return figure
