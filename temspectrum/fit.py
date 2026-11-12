# -*- coding: utf-8 -*-
"""Optional helper: fit a smooth layered model used as the reference spectrum.

The spectral inversion needs a reference spectrum mainly to set the
low-frequency behaviour and the sign convention.  A halfspace is often a
poor reference; a few-layer model fitted to the same gates is much better
and costs only a handful of 1-D forward evaluations.

This module is deliberately separate from the two core functions; it is a
convenience for the field-data example and can be replaced by any other
reference model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .forward import ForwardOperator
from .reference import LoopModel

__all__ = ["LayeredFitResult", "fit_layered_model"]


@dataclass
class LayeredFitResult:
    """Result of a layered-model fit."""

    model: LoopModel
    log_resistivity: np.ndarray
    log_thickness: np.ndarray
    rms: float
    relative_misfit: tuple[float, ...]
    cost: float
    success: bool
    nfev: int

    def parameters_dict(self) -> dict:
        return {
            "log10_resistivity": self.log_resistivity.tolist(),
            "log10_thickness": self.log_thickness.tolist(),
            "resistivity": self.model.resistivity.tolist(),
            "depth": self.model.depth.tolist(),
            "height": self.model.height,
            "radius": self.model.radius,
            "rx_offset": list(self.model.rx_offset),
            "rms": self.rms,
            "relative_misfit": list(self.relative_misfit),
        }


def fit_layered_model(
    operator: ForwardOperator,
    data,
    relative_error,
    *,
    n_layers: int = 3,
    height: float,
    radius: float,
    rx_offset=(0.0, 0.0, 0.0),
    initial=None,
    max_nfev: int = 200,
    verbose: bool = False,
) -> LayeredFitResult:
    """Fit ``n_layers`` resistivities and ``n_layers - 1`` thicknesses.

    Parameters
    ----------
    operator : ForwardOperator
        Operator whose channels and waveforms are used for the fit.
    data : sequence[ndarray]
        Observed decays, one per channel (same units as the operator).
    relative_error : sequence[ndarray]
        Relative errors of the observations.
    n_layers : int
        Number of earth layers below the air layer.
    height, radius, rx_offset
        Loop geometry passed to :class:`~temspectrum.reference.LoopModel`.
    initial : array_like, optional
        ``[log10(rho_1..rho_n), log10(h_1..h_{n-1})]``.  A smooth default
        is used when omitted.
    """
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scipy is required for the layered-model fit") from exc

    data = tuple(np.asarray(y, dtype=float) for y in data)
    relative_error = tuple(np.asarray(r, dtype=float) for r in relative_error)
    if len(data) != len(operator.channels):
        raise ValueError("data must have one entry per channel")
    if n_layers < 1:
        raise ValueError("n_layers must be at least 1")

    n_thick = n_layers - 1
    if initial is None:
        log_rho = np.linspace(2.0, 1.0, n_layers)
        log_thick = np.linspace(1.5, 2.0, n_thick)
        p0 = np.r_[log_rho, log_thick]
    else:
        p0 = np.asarray(initial, dtype=float)
        if p0.size != n_layers + n_thick:
            raise ValueError(
                f"initial has {p0.size} values, expected {n_layers + n_thick}"
            )
    lower = np.r_[np.zeros(n_layers), np.zeros(n_thick)]
    upper = np.r_[np.full(n_layers, np.log10(3000.0)), np.full(n_thick, 3.0)]

    def model_of(p):
        rho = 10.0 ** p[:n_layers]
        thick = 10.0 ** p[n_layers:]
        return LoopModel(
            resistivity=np.r_[1e20, rho],
            depth=np.r_[0.0, np.cumsum(thick)],
            height=height,
            radius=radius,
            rx_offset=rx_offset,
        )

    def residual(p):
        model = model_of(p)
        B = _spectrum(operator, model)
        predicted = operator.synthesize("real", B.real)
        out = [
            (predicted[j] - data[j]) / (relative_error[j] * data[j])
            for j in range(len(data))
        ]
        return np.concatenate(out)

    solution = least_squares(
        residual,
        np.clip(p0, lower + 1e-9, upper - 1e-9),
        bounds=(lower, upper),
        xtol=1e-6,
        ftol=1e-6,
        gtol=1e-6,
        max_nfev=max_nfev,
        verbose=1 if verbose else 0,
    )
    model = model_of(solution.x)
    B = _spectrum(operator, model)
    predicted = operator.synthesize("real", B.real)
    rel_misfit = tuple(
        float(np.sqrt(np.mean(((predicted[j] - data[j]) / data[j]) ** 2)))
        for j in range(len(data))
    )
    return LayeredFitResult(
        model=model,
        log_resistivity=np.asarray(solution.x[:n_layers]),
        log_thickness=np.asarray(solution.x[n_layers:]),
        rms=float(np.sqrt(np.mean(residual(solution.x) ** 2))),
        relative_misfit=rel_misfit,
        cost=float(solution.cost),
        success=bool(solution.success),
        nfev=int(solution.nfev),
    )


def _spectrum(operator: ForwardOperator, model: LoopModel):
    from .reference import loop_spectrum

    return loop_spectrum(operator.frequencies, model)
