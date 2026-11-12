# -*- coding: utf-8 -*-
"""Example 1 -- build the forward operator and synthesize responses.

Run from anywhere:

    python examples/01_forward_operator.py

The script builds two acquisition channels (a low moment and a high moment
with different waveforms and gate times), builds the discrete forward
operator, and uses it to synthesize the full-waveform response of a known
layered earth.  The two spectral representations (real/cosine and
imaginary/sine) must give the same time-domain response; their difference
is printed and plotted.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")  # empymod: skip slow numba compile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt

import temspectrum as ts
from plot_style import COLORS, MARKERS, label, legend, save_all, style, thesis_rc

OUT = ROOT / "results" / "01_forward_operator"

# ---------------------------------------------------------------------------
# 1. Channels: waveform + gate times
# ---------------------------------------------------------------------------
channels = [
    ts.Channel(
        "LM",
        np.logspace(-5, -3, 21),
        ts.triangle(-1.5e-3, -1.0e-3, -1e-10, 1.0),
    ),
    ts.Channel(
        "HM",
        np.logspace(-4, -2, 25),
        ts.trapezoid([-4.0e-3, -2.0e-3], [-0.3e-3, -1e-10], 1.0),
    ),
]
operator = ts.build_operator(channels)
print(operator)

# ---------------------------------------------------------------------------
# 2. A known earth: reference spectrum from a 3-layer model
# ---------------------------------------------------------------------------
model = ts.LoopModel(
    resistivity=[1e20, 120.0, 8.0, 60.0],
    depth=[0.0, 60.0, 160.0],
    height=35.0,
    radius=12.0,
)
spectrum = ts.loop_spectrum(operator.frequencies, model)
print(f"reference |B|: {np.abs(spectrum).min():.3e} .. {np.abs(spectrum).max():.3e} T/A")

# ---------------------------------------------------------------------------
# 3. Synthesize: real/cos and imaginary/sin representations
# ---------------------------------------------------------------------------
y_real = operator.synthesize("real", spectrum.real)
y_imag = operator.synthesize("imag", spectrum.imag)
for j, channel in enumerate(operator.channels):
    rel = np.max(np.abs(y_real[j] - y_imag[j]) / np.abs(y_real[j]))
    print(f"{channel.name}: max |y_real - y_imag| / |y| = {rel:.2e}")

# ---------------------------------------------------------------------------
# 4. Figure
# ---------------------------------------------------------------------------
with style():
    thesis_rc()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    fig.subplots_adjust(hspace=0.38, wspace=0.32, left=0.10, right=0.975, bottom=0.09, top=0.96)

    colors = {"LM": COLORS["blue"], "HM": COLORS["red"]}
    markers = {"LM": "o", "HM": "s"}

    # (a) waveforms
    ax = axes[0, 0]
    for channel in operator.channels:
        ax.plot(
            channel.waveform.time * 1e3,
            channel.waveform.amplitude,
            color=colors[channel.name],
            lw=1.3,
            label=channel.name,
        )
    label(ax, "time (ms)", "current (A)")
    ax.set_xlim(-4.5, 0.6)
    legend(ax, loc="upper left")

    # (b) reference spectrum
    ax = axes[0, 1]
    ax.loglog(operator.frequencies, np.abs(spectrum), color=COLORS["grey"], lw=1.3)
    label(ax, "frequency (Hz)", r"$|B|$  (T/A)")

    # (c) impulse response from the two representations
    ax = axes[1, 0]
    h_real = operator.impulse_response("real", spectrum.real)
    h_imag = operator.impulse_response("imag", spectrum.imag)
    ax.loglog(operator.step_times, np.abs(h_real), color=COLORS["blue"], lw=1.4, label="real / cos")
    ax.loglog(
        operator.step_times,
        np.abs(h_imag),
        color=COLORS["red"],
        lw=1.1,
        ls="--",
        label="imag / sin",
    )
    label(ax, "time (s)", r"$|h(t)|$  (T/s)")
    legend(ax, loc="lower left")

    # (d) full-waveform responses
    ax = axes[1, 1]
    for j, channel in enumerate(operator.channels):
        ax.loglog(
            channel.times,
            y_real[j],
            color=colors[channel.name],
            marker=markers[channel.name],
            ms=3.5,
            lw=1.2,
            mfc="none",
            label=f"{channel.name}  (real)",
        )
        ax.loglog(
            channel.times,
            y_imag[j],
            color=colors[channel.name],
            lw=1.0,
            ls="--",
        )
    label(ax, "time (s)", r"$|dB_z/dt|$  (T/s)")
    legend(ax, loc="lower left")

    save_all(fig, OUT, "forward_operator")

print(f"\nsaved to {OUT}")
