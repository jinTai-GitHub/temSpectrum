# -*- coding: utf-8 -*-
"""Example 2 -- extract a spectrum from synthetic data with known truth.

    python examples/02_synthetic_extraction.py

A three-layer earth is used to synthesize noisy gate data.  The workflow is
the same as for field data: first fit a smooth reference model to the gates
(optional helper), then extract the complex spectrum and compare it with
the known truth.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt

import temspectrum as ts
from plot_style import COLORS, label, legend, save_all, style, thesis_rc

OUT = ROOT / "results" / "02_synthetic_extraction"
RNG = np.random.default_rng(2024)

# ---------------------------------------------------------------------------
# 1. Operator and truth
# ---------------------------------------------------------------------------
channels = [
    ts.Channel("LM", np.logspace(-5, -3, 21), ts.triangle(-1.5e-3, -1.0e-3, -1e-10, 1.0)),
    ts.Channel("HM", np.logspace(-4, -2, 25), ts.trapezoid([-4e-3, -2e-3], [-0.3e-3, -1e-10], 1.0)),
]
operator = ts.build_operator(channels)
truth = ts.LoopModel(
    resistivity=[1e20, 120.0, 8.0, 60.0],
    depth=[0.0, 60.0, 160.0],
    height=35.0,
    radius=12.0,
)
B_true = ts.loop_spectrum(operator.frequencies, truth)

# ---------------------------------------------------------------------------
# 2. Synthetic noisy data
# ---------------------------------------------------------------------------
y_clean = operator.synthesize("real", B_true.real)
relative_error = [np.full(c.n_gates, 0.02) for c in operator.channels]
y_obs = [
    y * (1.0 + RNG.normal(0.0, rel, size=y.size))
    for y, rel in zip(y_clean, relative_error)
]

# ---------------------------------------------------------------------------
# 3. Reference model (optional helper; any reference spectrum works)
# ---------------------------------------------------------------------------
fit = ts.fit.fit_layered_model(
    operator,
    y_obs,
    relative_error,
    n_layers=3,
    height=truth.height,
    radius=truth.radius,
)
print(
    "fitted reference: rho = "
    + ", ".join(f"{v:.1f}" for v in fit.model.resistivity[1:])
    + " Ohm m; thickness = "
    + ", ".join(f"{v:.1f}" for v in np.diff(fit.model.depth))
    + " m"
)
print(f"true model:       rho = 120.0, 8.0, 60.0 Ohm m; thickness = 60.0, 100.0 m")
reference = ts.loop_spectrum(operator.frequencies, fit.model)

# ---------------------------------------------------------------------------
# 4. Extraction
# ---------------------------------------------------------------------------
result = ts.extract_spectrum(
    operator,
    y_obs,
    reference,
    relative_error=relative_error,
    obj_weights=[1, 1],
    lambda_factor=1e2,
    max_iter=100,
    verbose=False,
)
print(result.summary())
print("relative data misfit:", [f"{m:.2%}" for m in result.branches["real"].relative_misfit])

band = (operator.frequencies > 2.0) & (operator.frequencies < 2.0e4)
error = np.abs(result.complex - B_true) / np.abs(B_true)
print(
    f"complex spectrum error in {operator.frequencies[band][0]:.1f}-"
    f"{operator.frequencies[band][-1]:.0f} Hz: "
    f"median={np.median(error[band]):.1%}, p90={np.percentile(error[band], 90):.1%}"
)

# ---------------------------------------------------------------------------
# 5. Figure
# ---------------------------------------------------------------------------
with style():
    thesis_rc()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    fig.subplots_adjust(hspace=0.40, wspace=0.33, left=0.10, right=0.975, bottom=0.09, top=0.96)

    colors = {"LM": COLORS["blue"], "HM": COLORS["red"]}
    markers = {"LM": "o", "HM": "s"}

    # (a) observed and predicted decays
    ax = axes[0, 0]
    predicted = result.branches["real"].predicted
    for j, channel in enumerate(operator.channels):
        ax.loglog(
            channel.times,
            y_obs[j],
            color=colors[channel.name],
            marker=markers[channel.name],
            ms=3,
            lw=0,
            mfc="none",
            label=f"{channel.name} obs",
        )
        ax.loglog(channel.times, predicted[j], color=colors[channel.name], lw=1.3)
    label(ax, "time (s)", r"$|dB_z/dt|$  (T/s)")
    legend(ax, loc="lower left")

    # (b) amplitude
    ax = axes[0, 1]
    ax.loglog(operator.frequencies, np.abs(B_true), color=COLORS["grey"], lw=1.6, label="true")
    ax.loglog(
        operator.frequencies,
        np.abs(reference),
        color=COLORS["blue"],
        lw=1.0,
        ls=":",
        label="reference",
    )
    ax.loglog(
        operator.frequencies,
        np.abs(result.complex),
        color=COLORS["red"],
        lw=1.2,
        ls="--",
        label="extracted",
    )
    ax.axvspan(2.0, 2.0e4, color=COLORS["blue"], alpha=0.06, lw=0)
    label(ax, "frequency (Hz)", r"$|B|$  (T/A)")
    legend(ax, loc="lower right")

    # (c) phase
    ax = axes[1, 0]
    ax.semilogx(operator.frequencies, np.angle(B_true), color=COLORS["grey"], lw=1.6)
    ax.semilogx(operator.frequencies, np.angle(reference), color=COLORS["blue"], lw=1.0, ls=":")
    ax.semilogx(operator.frequencies, np.angle(result.complex), color=COLORS["red"], lw=1.2, ls="--")
    ax.axvspan(2.0, 2.0e4, color=COLORS["blue"], alpha=0.06, lw=0)
    label(ax, "frequency (Hz)", "phase (rad)")
    ax.set_ylim(-np.pi, 0.2)

    # (d) relative error
    ax = axes[1, 1]
    ax.loglog(operator.frequencies, np.maximum(error, 1e-4), color=COLORS["green"], lw=1.2)
    ax.axhline(0.1, color=COLORS["grey"], lw=0.8, ls=":")
    ax.axvspan(2.0, 2.0e4, color=COLORS["blue"], alpha=0.06, lw=0)
    label(ax, "frequency (Hz)", r"$|B_{\rm ext}-B_{\rm true}|/|B_{\rm true}|$")
    ax.set_ylim(1e-4, 3.0)

    save_all(fig, OUT, "synthetic_extraction")

print(f"\nsaved to {OUT}")
