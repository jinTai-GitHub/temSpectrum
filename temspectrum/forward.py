# -*- coding: utf-8 -*-
"""Forward operator: frequency-domain spectrum -> time-domain response.

For every acquisition channel (a waveform observed at a set of gate times)
the operator is a dense real matrix that maps one part of the complex
frequency response to the measured, waveform-convolved response:

    y(t) = A_real @ Re[B]        (real / cosine representation)
    y(t) = A_imag @ Im[B]        (imaginary / sine representation)

Both representations describe the same physical time-domain response and
must agree for a causal spectrum; they are *not* added together.  The
operator is built once per station (gate times and waveform) and can then
be used for both synthesis and inversion.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dlf import (
    DLF,
    convolution_matrix,
    frequency_to_impulse_matrix,
    lagged_frequency_grid,
    lagrange_interp_matrix,
    load_dlf,
    required_step_times,
)
from .waveform import Waveform

__all__ = ["Channel", "ForwardOperator", "build_operator"]


@dataclass(frozen=True)
class Channel:
    """One acquisition channel: observation times plus its current waveform."""

    name: str
    times: np.ndarray
    waveform: Waveform

    def __post_init__(self) -> None:
        t = np.asarray(self.times, dtype=float)
        if t.ndim != 1 or t.size < 2:
            raise ValueError("channel times must be a 1-D array with at least two gates")
        if not np.all(np.isfinite(t)) or np.any(t <= 0):
            raise ValueError("channel times must be finite and positive (after switch-off)")
        if not np.all(np.diff(t) > 0):
            raise ValueError("channel times must be strictly increasing")
        object.__setattr__(self, "times", t)

    @property
    def n_gates(self) -> int:
        return self.times.size


@dataclass
class ForwardOperator:
    """Discrete forward operator for a set of channels.

    Attributes
    ----------
    channels : tuple[Channel, ...]
    frequencies : ndarray
        Frequency grid (Hz) of the spectrum.
    step_times : ndarray
        Time grid (s) of the impulse response.
    step_times_ext : ndarray
        Extended time grid on which the DLF produces the impulse response.
    impulse_cos, impulse_sin : ndarray
        DLF matrices mapping ``Re[B]`` (cos) and ``Im[B]`` (sin) to the
        impulse response on ``step_times_ext``.
    interpolation : ndarray
        Matrix mapping ``step_times_ext`` to ``step_times``.
    matrices : dict[str, tuple[ndarray, ...]]
        ``matrices['real'][i]`` / ``matrices['imag'][i]`` for channel ``i``.
    """

    channels: tuple[Channel, ...]
    dlf: DLF
    frequencies: np.ndarray
    step_times: np.ndarray
    step_times_ext: np.ndarray
    impulse_cos: np.ndarray
    impulse_sin: np.ndarray
    interpolation: np.ndarray
    matrices: dict[str, tuple[np.ndarray, ...]] = field(default_factory=dict)

    @property
    def n_frequencies(self) -> int:
        return self.frequencies.size

    @property
    def n_steps(self) -> int:
        return self.step_times.size

    def channel_index(self, channel) -> int:
        if isinstance(channel, Channel):
            for i, candidate in enumerate(self.channels):
                if candidate is channel:
                    return i
            raise KeyError(f"channel {channel.name!r} does not belong to this operator")
        if isinstance(channel, str):
            names = [c.name for c in self.channels]
            if channel not in names:
                raise KeyError(f"unknown channel {channel!r}; have {names}")
            return names.index(channel)
        return int(channel)

    def matrix(self, channel, part: str = "real") -> np.ndarray:
        """Return the ``(n_gates, n_frequencies)`` matrix of one channel."""
        if part not in ("real", "imag"):
            raise ValueError("part must be 'real' or 'imag'")
        return self.matrices[part][self.channel_index(channel)]

    def step_matrix(self, part: str = "real") -> np.ndarray:
        """Matrix ``D`` with ``h = D @ spectrum_part`` on ``step_times``."""
        if part == "real":
            return self.interpolation @ self.impulse_cos
        if part == "imag":
            return -self.interpolation @ self.impulse_sin
        raise ValueError("part must be 'real' or 'imag'")

    def impulse_response(self, part: str, spectrum_part) -> np.ndarray:
        """Impulse response on ``step_times`` from one part of the spectrum."""
        values = np.asarray(spectrum_part, dtype=float)
        if values.shape != self.frequencies.shape:
            raise ValueError(
                f"spectrum has shape {values.shape}, expected {self.frequencies.shape}"
            )
        return self.step_matrix(part) @ values

    def synthesize(self, part: str, spectrum_part, channel=None) -> np.ndarray:
        """Synthesize the full-waveform response of one channel.

        Parameters
        ----------
        part : {'real', 'imag'}
            Which part of the complex spectrum is provided.
        spectrum_part : ndarray
            Real or imaginary part of ``B`` on ``operator.frequencies``.
        channel : int or str, optional
            Channel index/name.  If omitted a list (one array per channel)
            is returned.
        """
        values = np.asarray(spectrum_part, dtype=float)
        if values.shape != self.frequencies.shape:
            raise ValueError(
                f"spectrum has shape {values.shape}, expected {self.frequencies.shape}"
            )
        if channel is None:
            return [A @ values for A in self.matrices[part]]
        return self.matrix(channel, part) @ values

    def synthesize_complex(self, spectrum, channel=None):
        """Return ``(y_from_real_part, y_from_imag_part)``.

        For a physical (causal) spectrum the two arrays agree; comparing
        them is a useful self-check of the operator and of the data sign
        convention.
        """
        spec = np.asarray(spectrum, dtype=complex)
        if spec.shape != self.frequencies.shape:
            raise ValueError(
                f"spectrum has shape {spec.shape}, expected {self.frequencies.shape}"
            )
        return self.synthesize("real", spec.real, channel), self.synthesize(
            "imag", spec.imag, channel
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        gates = ", ".join(f"{c.name}:{c.n_gates}" for c in self.channels)
        return (
            f"ForwardOperator(channels=[{gates}], n_freq={self.n_frequencies}, "
            f"n_step={self.n_steps}, {self.frequencies[0]:.2e}-"
            f"{self.frequencies[-1]:.2e} Hz)"
        )


def build_operator(
    channels,
    dlf: DLF | None = None,
    *,
    interp_order: int = 5,
    n_quad: int = 3,
) -> ForwardOperator:
    """Build the forward operator for one or more channels.

    Parameters
    ----------
    channels : sequence[Channel]
        Acquisition channels.  All share the same frequency grid; each has
        its own gate times and waveform.
    dlf : DLF, optional
        Digital linear filter; defaults to the bundled ``key_81_2009``.
    interp_order : int
        Order of the Lagrange interpolation from the DLF time grid to the
        required impulse-response times.
    n_quad : int
        Gauss-Legendre points per waveform segment.

    Returns
    -------
    ForwardOperator
    """
    channels = tuple(channels)
    if not channels:
        raise ValueError("at least one channel is required")
    names = [c.name for c in channels]
    if len(set(names)) != len(names):
        raise ValueError("channel names must be unique")
    dlf = dlf or load_dlf()

    step_times = required_step_times(
        dlf,
        [c.times for c in channels],
        [c.waveform.time for c in channels],
    )
    frequencies, step_times_ext = lagged_frequency_grid(dlf, step_times)
    interpolation = lagrange_interp_matrix(
        np.log(step_times), np.log(step_times_ext), order=interp_order
    )
    impulse_cos = frequency_to_impulse_matrix(
        dlf, step_times_ext, frequencies, kind="cos"
    )
    impulse_sin = frequency_to_impulse_matrix(
        dlf, step_times_ext, frequencies, kind="sin"
    )

    step_cos = interpolation @ impulse_cos
    step_sin = interpolation @ impulse_sin

    matrices = {"real": [], "imag": []}
    for channel in channels:
        conv = convolution_matrix(
            step_times,
            channel.times,
            channel.waveform.time,
            channel.waveform.amplitude,
            n_quad=n_quad,
        )
        matrices["real"].append(conv @ step_cos)
        matrices["imag"].append(-(conv @ step_sin))

    return ForwardOperator(
        channels=channels,
        dlf=dlf,
        frequencies=frequencies,
        step_times=step_times,
        step_times_ext=step_times_ext,
        impulse_cos=impulse_cos,
        impulse_sin=impulse_sin,
        interpolation=interpolation,
        matrices={k: tuple(v) for k, v in matrices.items()},
    )
