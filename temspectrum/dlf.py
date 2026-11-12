# -*- coding: utf-8 -*-
"""Digital linear filter (DLF) machinery.

The DLF turns a frequency-domain response on a logarithmic frequency grid
into the corresponding time-domain impulse response on a logarithmic time
grid.  The implementation follows the 2009 Key filter used throughout the
original ``time2FreqTEM`` code (81 coefficients, ``key_81_2009``).

Only NumPy is required here; the filter coefficients are bundled with the
package in ``temspectrum/data/key81_2009.npz``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

_TINY = 1e-15

__all__ = [
    "DLF",
    "load_dlf",
    "required_step_times",
    "lagged_frequency_grid",
    "frequency_to_impulse_matrix",
    "lagrange_interp_matrix",
    "convolution_matrix",
]


@dataclass(frozen=True)
class DLF:
    """A digital linear filter for a sine/cosine transform.

    Parameters
    ----------
    base : (n,) ndarray
        Abscissae ``b_i`` of the filter.
    sin, cos : (n,) ndarray
        Sine- and cosine-transform weights.
    factor : float
        Logarithmic step, ``b_{i+1}/b_i = factor``.
    name : str
        Human readable identifier.
    """

    base: np.ndarray
    sin: np.ndarray
    cos: np.ndarray
    factor: float
    name: str = "key_81_2009"

    def __post_init__(self) -> None:
        base = np.asarray(self.base, dtype=float)
        sin = np.asarray(self.sin, dtype=float)
        cos = np.asarray(self.cos, dtype=float)
        if base.ndim != 1 or sin.shape != base.shape or cos.shape != base.shape:
            raise ValueError("base, sin and cos must be 1-D arrays of equal length")
        if not np.all(np.diff(base) > 0):
            raise ValueError("base must be strictly increasing")
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "sin", sin)
        object.__setattr__(self, "cos", cos)
        object.__setattr__(self, "factor", float(self.factor))

    @property
    def length(self) -> int:
        return self.base.size

    @property
    def log_step(self) -> float:
        """Natural-log spacing between adjacent filter abscissae."""
        return float(np.log(self.factor))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"DLF(name={self.name!r}, n={self.length}, factor={self.factor:.8f})"


def load_dlf(name: str = "key_81_2009") -> DLF:
    """Load a bundled DLF by name (currently only ``key_81_2009``)."""
    if name != "key_81_2009":
        raise ValueError(f"unknown DLF {name!r}; bundled filter is 'key_81_2009'")
    path = Path(__file__).resolve().parent / "data" / "key81_2009.npz"
    with np.load(path) as data:
        return DLF(
            base=data["base"],
            sin=data["sin"],
            cos=data["cos"],
            factor=float(np.ravel(data["factor"])[0]),
            name=name,
        )


def _as_1d_positive(name: str, values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        arr = np.ravel(arr)
    if arr.size < 2:
        raise ValueError(f"{name} must contain at least two samples")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError(f"{name} must be finite and strictly positive")
    if not np.all(np.diff(arr) > 0):
        raise ValueError(f"{name} must be strictly increasing")
    return arr


def _geometric_grid(t_max: float, t_min: float, factor: float) -> np.ndarray:
    """Geometric grid with ratio ``factor`` ending exactly at ``t_max``.

    The first sample is the largest grid point that does not exceed
    ``t_min``.
    """
    if not (t_max > 0 and t_min > 0):
        raise ValueError("times must be positive")
    if t_min > t_max:
        t_min, t_max = t_max, t_min
    n = int(np.ceil(np.log(t_max / t_min) / np.log(factor))) + 1
    n = max(n, 2)
    return t_max / factor ** np.arange(n - 1, -1, -1, dtype=float)


def required_step_times(
    dlf: DLF,
    obs_times,
    wave_times,
    *,
    t_floor: float = 1e-12,
) -> np.ndarray:
    """Time grid on which the impulse response must be known.

    For every observation time ``t`` and every waveform node ``tau`` the
    convolution needs the impulse response at ``t - tau``.  The union of
    those intervals, for all channels, is

    ``[min(t.min() - wave.max()), max(t.max() - wave.min())]``.

    The grid is geometric with the DLF spacing so that it can be mapped to
    the DLF frequency grid exactly.

    Parameters
    ----------
    obs_times, wave_times : sequence of array_like
        One entry per channel.
    """
    obs_list = [_as_1d_positive("obs_times", t) for t in obs_times]
    wave_list = []
    for w in wave_times:
        w = np.asarray(w, dtype=float)
        if w.ndim != 1 or w.size < 2:
            raise ValueError("every waveform needs at least two nodes")
        if not np.all(np.diff(w) > 0):
            raise ValueError("waveform times must be strictly increasing")
        wave_list.append(w)

    lows, highs = [], []
    for t, w in zip(obs_list, wave_list):
        lows.append(t.min() - w.max())
        highs.append(t.max() - w.min())
    t_lo = max(min(lows), t_floor)
    t_hi = max(highs)
    if t_hi <= t_lo:
        raise ValueError("observation times do not follow the waveform")
    return _geometric_grid(t_hi, t_lo, dlf.factor)


def lagged_frequency_grid(dlf: DLF, step_times) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies and extended time grid required by the lagged convolution.

    Returns
    -------
    freqs : (nfreq,) ndarray
        Frequencies in Hz.
    step_times_ext : (nstep_ext,) ndarray
        Time samples (s) on which the filter produces the impulse response.
        ``len(freqs) == len(step_times_ext) + len(dlf.base) - 1``.
    """
    step_times = _as_1d_positive("step_times", step_times)
    a = dlf.log_step
    r_max = step_times[-1]
    b = dlf.base
    bi_r_min = b.min() / r_max
    bi_r_max = b.max() / step_times[0]

    n_blocks = np.log(bi_r_max / bi_r_min) / a
    if np.isclose(n_blocks, np.round(n_blocks), atol=1e-10):
        n_blocks = int(np.round(n_blocks))
    else:
        n_blocks = int(np.ceil(n_blocks)) + 1
    omega = bi_r_min * np.exp(np.arange(n_blocks + 1, dtype=float) * a)

    n_ext = len(omega) - len(b) + 1
    step_ext = r_max / np.exp(np.arange(n_ext - 1, -1, -1, dtype=float) * a)
    return omega / (2.0 * np.pi), step_ext


def frequency_to_impulse_matrix(
    dlf: DLF,
    step_times_ext,
    freqs,
    kind: str = "cos",
) -> np.ndarray:
    """Matrix ``H`` such that ``h = H @ f``.

    ``f`` is the frequency-domain response (real part for ``kind='cos'`` or
    imaginary part for ``kind='sin'``) on ``freqs``; ``h`` is the
    corresponding time-domain impulse response on ``step_times_ext``.

    The returned matrix includes the ``2/pi`` factor of the one-sided
    Fourier transform and the ``1/t`` factor of the DLF rule.
    """
    if kind not in ("sin", "cos"):
        raise ValueError("kind must be 'sin' or 'cos'")
    step = _as_1d_positive("step_times_ext", step_times_ext)
    freqs = _as_1d_positive("freqs", freqs)
    n = dlf.length
    if n + len(step) - 1 != len(freqs):
        raise ValueError(
            f"inconsistent grids: len(dlf) + len(step) - 1 = {n + len(step) - 1}, "
            f"len(freqs) = {len(freqs)}"
        )
    coeff = np.asarray(getattr(dlf, kind), dtype=float)
    mat = np.zeros((len(step), len(freqs)), dtype=float)
    start = len(freqs) - n
    for i in range(len(step)):
        mat[i, start - i:start - i + n] = coeff
    mat /= step[:, None]
    return mat * (2.0 / np.pi)


def lagrange_interp_matrix(x_wanted, x_nodes, order: int = 5) -> np.ndarray:
    """Lagrange interpolation matrix ``P`` with ``y(x_wanted) = P @ y(x_nodes)``.

    The target points are interpolated with ``order + 1`` neighbouring
    nodes in ``x`` (typically ``log(t)``).  Values outside the node range
    are extrapolated with the nearest stencil.
    """
    if order < 1:
        raise ValueError("order must be >= 1")
    x_nodes = np.asarray(x_nodes, dtype=float)
    x_wanted = np.asarray(x_wanted, dtype=float)
    if x_nodes.ndim != 1 or np.any(np.diff(x_nodes) <= 0):
        raise ValueError("x_nodes must be a strictly increasing 1-D array")
    if x_wanted.ndim != 1:
        raise ValueError("x_wanted must be 1-D")

    if x_wanted.shape == x_nodes.shape and np.allclose(x_wanted, x_nodes, rtol=1e-12, atol=0):
        return np.eye(x_nodes.size)

    n_nodes = x_nodes.size
    left = order // 2
    right = order // 2 + (1 if order % 2 else 0)
    if n_nodes <= order:
        raise ValueError("not enough interpolation nodes for the requested order")

    idx = np.searchsorted(x_nodes, x_wanted) - 1
    idx = np.clip(idx, left, n_nodes - 1 - right)
    mat = np.zeros((x_wanted.size, n_nodes), dtype=float)
    for row, (i, x) in enumerate(zip(idx, x_wanted)):
        cols = np.arange(i - left, i + right + 1)
        x_seg = x_nodes[cols]
        # Lagrange basis, computed with the products of differences
        basis = np.ones(cols.size, dtype=float)
        for j in range(cols.size):
            for k in range(cols.size):
                if j != k:
                    basis[j] *= (x - x_seg[k]) / (x_seg[j] - x_seg[k])
        mat[row, cols] = basis
    return mat


def _hermite_basis(x, x0, x1):
    """Cubic Hermite basis on ``[x0, x1]`` (value and derivative)."""
    a0 = (1.0 + 2.0 * (x - x0) / (x1 - x0)) * ((x - x1) / (x0 - x1)) ** 2
    a1 = (1.0 + 2.0 * (x - x1) / (x0 - x1)) * ((x - x0) / (x1 - x0)) ** 2
    b0 = (x - x0) * ((x - x1) / (x0 - x1)) ** 2
    b1 = (x - x1) * ((x - x0) / (x1 - x0)) ** 2
    return a0, a1, b0, b1


def convolution_matrix(
    step_times,
    obs_times,
    wave_times,
    wave_amplitudes,
    n_quad: int = 3,
) -> np.ndarray:
    """Time-domain convolution matrix for a piecewise-linear waveform.

    ``y = C @ h`` where ``h`` is the impulse response sampled at
    ``step_times`` and ``y`` is the system response at ``obs_times``:

    ``y(t) = integral I'(tau) h(t - tau) dtau``.

    Each waveform segment is integrated with ``n_quad`` Gauss-Legendre
    points; ``h`` is interpolated in ``log(t)`` with cubic Hermite
    polynomials.  Contributions with ``t - tau <= 0`` vanish because the
    TEM impulse response is causal.
    """
    step_times = _as_1d_positive("step_times", step_times)
    obs_times = np.asarray(obs_times, dtype=float)
    wave_times = np.asarray(wave_times, dtype=float)
    wave_amplitudes = np.asarray(wave_amplitudes, dtype=float)
    if wave_times.ndim != 1 or wave_amplitudes.shape != wave_times.shape:
        raise ValueError("wave_times and wave_amplitudes must be 1-D and equally long")
    if not np.all(np.diff(wave_times) > 0):
        raise ValueError("wave_times must be strictly increasing")

    dt = np.diff(wave_times)
    di = np.diff(wave_amplitudes)
    didt = di / dt

    log_step = np.log(step_times)
    n_step = step_times.size
    out = np.zeros((obs_times.size, n_step), dtype=float)

    gx, gw = np.polynomial.legendre.leggauss(n_quad)

    for seg in range(didt.size):
        if didt[seg] == 0.0:
            continue
        t_left = wave_times[seg]
        t_right = wave_times[seg + 1]

        # y_lower = t - tau_right, y_upper = t - tau_left
        y_lower = np.maximum(obs_times - t_right, 0.0)
        y_upper = np.minimum(obs_times - t_left, step_times[-1])
        valid = (obs_times > t_left) & (y_lower <= y_upper)
        if not np.any(valid):
            continue
        rows = np.nonzero(valid)[0]
        lo = y_lower[rows]
        hi = y_upper[rows]
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)

        for q in range(n_quad):
            yq = mid + half * gx[q]
            logy = np.log(np.maximum(yq, _TINY))
            # clamp to the available impulse-response range (same convention
            # as the original implementation: no extrapolation beyond the grid)
            logy = np.clip(logy, log_step[0], log_step[-1])
            idx = np.searchsorted(log_step, logy, side="right")
            idx = np.clip(idx, 1, n_step - 1)

            a0, a1, b0, b1 = _hermite_basis(
                logy, log_step[idx - 1], log_step[idx]
            )
            w = -didt[seg] * half * gw[q]

            # value terms
            np.add.at(out, (rows, idx - 1), w * a0)
            np.add.at(out, (rows, idx), w * a1)

            # derivative at the left node
            left_col = np.where(idx == 1, 0, idx - 2)
            left_den = np.where(
                idx == 1,
                log_step[1] - log_step[0],
                log_step[idx] - log_step[np.maximum(idx - 2, 0)],
            )
            np.add.at(out, (rows, left_col), -w * b0 / left_den)
            np.add.at(out, (rows, idx), w * b0 / left_den)

            # derivative at the right node
            right_col = np.where(idx == n_step - 1, n_step - 2, idx + 1)
            right_den = np.where(
                idx == n_step - 1,
                log_step[-1] - log_step[-2],
                log_step[np.minimum(idx + 1, n_step - 1)] - log_step[idx - 1],
            )
            np.add.at(out, (rows, idx - 1), -w * b1 / right_den)
            np.add.at(out, (rows, right_col), w * b1 / right_den)

    return out
