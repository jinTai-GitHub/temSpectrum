# -*- coding: utf-8 -*-
"""Resample an extracted spectrum onto the frequencies used by an inversion.

The extraction returns the spectrum on the DLF frequency grid (typically
100+ points, from ~1e-3 Hz to ~1e8 Hz).  AEM interpretation and 3-D
inversion only use a handful of well-constrained frequencies, so this
optional stage interpolates the complex spectrum **and its uncertainty**
onto a requested frequency list.

Interpolation is done on ``log10(f)`` (the natural variable for EM
spectra) with PCHIP by default.  The standard deviation is interpolated
directly and clipped at zero; the reference spectrum is interpolated the
same way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

from .extract import SpectrumResult

__all__ = [
    "SampledSpectrum",
    "resample_spectrum",
    "DEFAULT_AEM_FREQUENCIES",
    "DEFAULT_AEM_FREQUENCIES_3",
]

#: Five log-spaced frequencies inside the SkyTEM band (~20 Hz to ~20 kHz).
DEFAULT_AEM_FREQUENCIES = (25.0, 100.0, 400.0, 1600.0, 6400.0)
#: A cheaper three-frequency subset (subset of the five above).
DEFAULT_AEM_FREQUENCIES_3 = (100.0, 400.0, 1600.0)


@dataclass
class SampledSpectrum:
    """A complex spectrum sampled at a small set of target frequencies."""

    frequency: np.ndarray
    real: np.ndarray | None
    imag: np.ndarray | None
    std_real: np.ndarray | None
    std_imag: np.ndarray | None
    reference: np.ndarray | None = None
    source_frequency: np.ndarray | None = None

    def __post_init__(self) -> None:
        f = np.asarray(self.frequency, dtype=float)
        if f.ndim != 1 or np.any(f <= 0):
            raise ValueError("frequency must be a positive 1-D array")
        object.__setattr__(self, "frequency", f)
        for name in ("real", "imag", "std_real", "std_imag", "reference"):
            value = getattr(self, name)
            if value is not None:
                value = np.asarray(value)
                if value.shape != f.shape:
                    raise ValueError(f"{name} has shape {value.shape}, expected {f.shape}")
                object.__setattr__(self, name, value)

    @property
    def complex(self) -> np.ndarray:
        real = self.real if self.real is not None else np.zeros_like(self.frequency)
        imag = self.imag if self.imag is not None else np.zeros_like(self.frequency)
        return real + 1j * imag

    @property
    def amplitude(self) -> np.ndarray:
        return np.abs(self.complex)

    @property
    def phase(self) -> np.ndarray:
        return np.angle(self.complex)

    @property
    def amplitude_std(self) -> np.ndarray:
        amp = self.amplitude
        out = np.zeros_like(amp)
        if self.std_real is None or self.std_imag is None:
            std = self.std_real if self.std_real is not None else self.std_imag
            return np.abs(std) if std is not None else out
        mask = amp > 0
        out[mask] = np.sqrt(
            (self.real[mask] / amp[mask] * self.std_real[mask]) ** 2
            + (self.imag[mask] / amp[mask] * self.std_imag[mask]) ** 2
        )
        out[~mask] = np.sqrt(self.std_real[~mask] ** 2 + self.std_imag[~mask] ** 2)
        return out

    def as_columns(self) -> dict[str, np.ndarray]:
        """Convenience arrays for tabular output."""
        return {
            "frequency": self.frequency,
            "real": self.real,
            "imag": self.imag,
            "std_real": self.std_real,
            "std_imag": self.std_imag,
            "amplitude": self.amplitude,
            "amplitude_std": self.amplitude_std,
            "phase": self.phase,
        }


def _interpolator(x, y, method: str, extrapolate: bool):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if method == "pchip":
        return PchipInterpolator(x, y, extrapolate=extrapolate)
    if method == "linear":
        from scipy.interpolate import interp1d

        return interp1d(
            x, y, kind="linear", bounds_error=not extrapolate,
            fill_value="extrapolate" if extrapolate else np.nan,
        )
    raise ValueError("method must be 'pchip' or 'linear'")


def resample_spectrum(
    result: SpectrumResult,
    frequencies,
    *,
    method: str = "pchip",
    extrapolate: bool = False,
) -> SampledSpectrum:
    """Interpolate ``result`` onto ``frequencies`` (Hz).

    Parameters
    ----------
    result : SpectrumResult
        Output of :func:`temspectrum.extract_spectrum`.
    frequencies : array_like
        Target frequencies (Hz), strictly positive.
    method : {'pchip', 'linear'}
        Interpolation in ``log10(f)``.
    extrapolate : bool
        If False (default), target frequencies outside the extracted range
        raise ``ValueError``.

    Returns
    -------
    SampledSpectrum
    """
    target = np.asarray(frequencies, dtype=float).ravel()
    if target.size == 0 or np.any(target <= 0):
        raise ValueError("frequencies must be a non-empty positive array")
    if np.any(np.diff(target) <= 0):
        order = np.argsort(target)
        if np.any(np.diff(target[order]) <= 0):
            raise ValueError("frequencies must be unique")
        target = target[order]

    source = np.asarray(result.frequency, dtype=float)
    lo, hi = source[0], source[-1]
    if not extrapolate and (target[0] < lo * (1 - 1e-12) or target[-1] > hi * (1 + 1e-12)):
        raise ValueError(
            f"target frequencies [{target[0]:.3g}, {target[-1]:.3g}] Hz are outside "
            f"the extracted range [{lo:.3g}, {hi:.3g}] Hz; set extrapolate=True "
            "or choose frequencies inside the data band"
        )

    xs = np.log10(source)
    xt = np.log10(target)

    def sample(values):
        if values is None:
            return None
        return _interpolator(xs, values, method, extrapolate)(xt)

    std_real = np.maximum(sample(result.std_real), 0.0) if result.std_real is not None else None
    std_imag = np.maximum(sample(result.std_imag), 0.0) if result.std_imag is not None else None
    reference = None
    if result.reference is not None:
        ref = np.asarray(result.reference, dtype=complex)
        reference = sample(ref.real) + 1j * sample(ref.imag)

    return SampledSpectrum(
        frequency=target,
        real=sample(result.real),
        imag=sample(result.imag),
        std_real=std_real,
        std_imag=std_imag,
        reference=reference,
        source_frequency=source,
    )
