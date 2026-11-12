# -*- coding: utf-8 -*-
"""Reference spectra for a horizontal loop over a 1-D layered earth.

This module is optional: the operator itself has no electromagnetic
solver and only needs a reference spectrum, which can come from any source
(another forward code, a previously inverted model, a halfspace, ...).
The helper here uses :mod:`empymod` (installed separately).

Convention
----------
``B = mu0 * H`` with the ``exp(+i omega t)`` time convention and ``z``
positive downwards.  For a loop above a conductive earth the secondary
``Re(B)`` and ``Im(B)`` are both negative at the frequencies of interest;
the measured switch-off decay is positive and corresponds to ``-p`` with
``p = -Re(B)`` / ``-Im(B)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MU0 = 4e-7 * np.pi

__all__ = ["LoopModel", "equivalent_radius", "loop_spectrum", "halfspace_spectrum"]


@dataclass
class LoopModel:
    """1-D layered earth seen by a horizontal loop.

    Parameters
    ----------
    resistivity : array_like
        Layer resistivities (Ohm m), top layer first.  The top layer is
        normally the air layer ``1e20``.
    depth : array_like
        Interface depths (m), including the air/earth interface ``0``.
        ``len(resistivity) == len(depth) + 1``.
    height : float
        Loop altitude above the ground (m, positive upwards).
    radius : float
        Equivalent loop radius (m).
    n_turns : float
        Number of turns represented in the reference moment.
    current : float
        Current (A) used for the reference spectrum.
    rx_offset : tuple
        Receiver offset from the loop centre in the local frame
        ``(x, y, dz)`` with ``dz`` positive downwards.  The SkyTEM
        receiver, for example, sits at ``(-13.25, 0, 2)`` m.
    """

    resistivity: np.ndarray
    depth: np.ndarray
    height: float
    radius: float
    n_turns: float = 1.0
    current: float = 1.0
    rx_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        res = np.asarray(self.resistivity, dtype=float)
        dep = np.asarray(self.depth, dtype=float)
        if res.ndim != 1 or dep.ndim != 1:
            raise ValueError("resistivity and depth must be 1-D")
        if res.size != dep.size + 1:
            raise ValueError("len(resistivity) must equal len(depth) + 1")
        if np.any(res <= 0):
            raise ValueError("resistivities must be positive")
        object.__setattr__(self, "resistivity", res)
        object.__setattr__(self, "depth", dep)
        object.__setattr__(self, "rx_offset", tuple(float(v) for v in self.rx_offset))


def equivalent_radius(area: float) -> float:
    """Radius of a circle with the same area as the transmitter loop."""
    return float(np.sqrt(float(area) / np.pi))


def loop_spectrum(frequencies, model: LoopModel) -> np.ndarray:
    """Secondary ``B`` (T) of a horizontal loop over a layered earth.

    Parameters
    ----------
    frequencies : array_like
        Frequencies in Hz.
    model : LoopModel

    Returns
    -------
    complex ndarray
        ``B = mu0 * H`` on ``frequencies``.
    """
    try:
        import empymod
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "empymod is required for reference spectra; install it with "
            "'pip install empymod', or pass a reference spectrum computed elsewhere"
        ) from exc

    freq = np.asarray(frequencies, dtype=float)
    if freq.ndim != 1 or np.any(freq <= 0):
        raise ValueError("frequencies must be a positive 1-D array")

    z_src = -float(model.height)  # empymod: z positive downwards
    dx, dy, dz = model.rx_offset
    strength = float(model.current) * 2.0 * np.pi * float(model.radius) * float(model.n_turns)
    eperm = np.zeros_like(model.resistivity)
    out = empymod.model.bipole(
        src=[float(model.radius), 0.0, z_src, 90.0, 0.0],
        rec=[dx, dy, z_src + dz, 0.0, 90.0],
        depth=model.depth,
        res=model.resistivity,
        freqtime=freq,
        strength=strength,
        epermH=eperm,
        mrec=True,
        signal=None,
        xdirect=None,  # secondary field only
        verb=0,
    )
    return np.asarray(out) * MU0


def halfspace_spectrum(
    frequencies,
    resistivity: float,
    *,
    height: float,
    radius: float,
    n_turns: float = 1.0,
    rx_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Convenience wrapper for a ``1e20 / resistivity`` halfspace."""
    model = LoopModel(
        resistivity=np.array([1e20, float(resistivity)]),
        depth=np.array([0.0]),
        height=height,
        radius=radius,
        n_turns=n_turns,
        rx_offset=rx_offset,
    )
    return loop_spectrum(frequencies, model)
