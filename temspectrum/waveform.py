# -*- coding: utf-8 -*-
"""Piecewise-linear current waveforms.

A waveform is a set of nodes ``(time, amplitude)``; the current is linear
between nodes and zero outside the node range.  Times are in seconds and
are normally negative (before the switch-off at ``t = 0``); the switch-off
tail may extend to small positive times.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Waveform", "step_off", "trapezoid", "triangle", "half_sine"]


@dataclass(frozen=True)
class Waveform:
    """A piecewise-linear current waveform.

    Parameters
    ----------
    time : (n,) ndarray
        Node times (s), strictly increasing.
    amplitude : (n,) ndarray
        Current at the nodes (A, or a unit-normalised shape).
    name : str
        Optional label.
    """

    time: np.ndarray
    amplitude: np.ndarray
    name: str = ""

    def __post_init__(self) -> None:
        t = np.asarray(self.time, dtype=float)
        a = np.asarray(self.amplitude, dtype=float)
        if t.ndim != 1 or a.ndim != 1 or t.size != a.size:
            raise ValueError("time and amplitude must be 1-D arrays of equal length")
        if t.size < 2:
            raise ValueError("a waveform needs at least two nodes")
        if not np.all(np.isfinite(t)) or not np.all(np.isfinite(a)):
            raise ValueError("waveform nodes must be finite")
        if not np.all(np.diff(t) > 0):
            raise ValueError("waveform times must be strictly increasing")
        object.__setattr__(self, "time", t)
        object.__setattr__(self, "amplitude", a)

    @property
    def duration(self) -> float:
        return float(self.time[-1] - self.time[0])

    @property
    def peak(self) -> float:
        return float(np.max(np.abs(self.amplitude)))

    def scaled(self, factor: float, name: str | None = None) -> "Waveform":
        """Return a copy with the amplitude multiplied by ``factor``."""
        return Waveform(self.time, self.amplitude * float(factor), name or self.name)

    def shifted(self, dt: float, name: str | None = None) -> "Waveform":
        """Return a copy shifted in time by ``dt`` seconds."""
        return Waveform(self.time + float(dt), self.amplitude, name or self.name)

    def __call__(self, t) -> np.ndarray:
        """Linearly interpolate the current; zero outside the node range."""
        t = np.asarray(t, dtype=float)
        return np.interp(t, self.time, self.amplitude, left=0.0, right=0.0)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"Waveform(name={self.name!r}, nodes={self.time.size}, "
            f"t=[{self.time[0]:.3e}, {self.time[-1]:.3e}] s, peak={self.peak:.3g})"
        )


def _add_zero_ends(time, amplitude, eps=1e-12):
    """Pad a waveform with zero-current nodes so that it starts/ends at zero."""
    t = np.asarray(time, dtype=float)
    a = np.asarray(amplitude, dtype=float)
    if a[0] != 0.0:
        t = np.r_[t[0] - eps, t]
        a = np.r_[0.0, a]
    if a[-1] != 0.0:
        t = np.r_[t, t[-1] + eps]
        a = np.r_[a, 0.0]
    return t, a


def step_off(
    start_time: float,
    end_time: float = -1e-10,
    amplitude: float = 1.0,
    name: str = "step-off",
) -> Waveform:
    """Ideal step-off current: on during ``[start_time, end_time]`` then off.

    ``end_time`` is normally a tiny negative number; the switch happens
    just before ``t = 0`` so that the observation times are all positive.
    """
    if not start_time < end_time < 0.0:
        raise ValueError("require start_time < end_time < 0")
    t = [start_time - 1e-12, start_time, end_time, 0.0]
    a = [0.0, amplitude, amplitude, 0.0]
    return Waveform(np.asarray(t), np.asarray(a), name)


def trapezoid(
    ramp_on,
    ramp_off,
    amplitude: float = 1.0,
    name: str = "trapezoid",
) -> Waveform:
    """Trapezoidal current pulse.

    ``ramp_on = (t1, t2)`` and ``ramp_off = (t3, t4)`` are the start/end of
    the rising and falling edges.  The current is zero outside
    ``[t1, t4]``.
    """
    t1, t2 = map(float, ramp_on)
    t3, t4 = map(float, ramp_off)
    if not (t1 < t2 <= t3 < t4):
        raise ValueError("require t1 < t2 <= t3 < t4")
    t = np.array([t1 - 1e-12, t1, t2, t3, t4, t4 + 1e-12])
    a = np.array([0.0, 0.0, amplitude, amplitude, 0.0, 0.0])
    return Waveform(t, a, name)


def triangle(
    start_time: float,
    top_time: float,
    end_time: float,
    amplitude: float = 1.0,
    name: str = "triangle",
) -> Waveform:
    """Triangular current pulse rising at ``start_time`` and ending at ``end_time``."""
    if not start_time < top_time < end_time:
        raise ValueError("require start_time < top_time < end_time")
    t = np.array([start_time - 1e-12, start_time, top_time, end_time, end_time + 1e-12])
    a = np.array([0.0, 0.0, amplitude, 0.0, 0.0])
    return Waveform(t, a, name)


def half_sine(
    start_time: float,
    end_time: float,
    amplitude: float = 1.0,
    n_nodes: int = 41,
    name: str = "half-sine",
) -> Waveform:
    """Half-sine current pulse on ``[start_time, end_time]``."""
    if not start_time < end_time:
        raise ValueError("require start_time < end_time")
    t = np.linspace(start_time, end_time, int(n_nodes))
    a = amplitude * np.sin(np.pi * (t - start_time) / (end_time - start_time))
    t, a = _add_zero_ends(t, a)
    return Waveform(t, a, name)
