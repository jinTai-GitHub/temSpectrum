# -*- coding: utf-8 -*-
"""Extraction of the complex frequency response from gate data.

Two independent log-domain inversions are run: one for the real part of
the spectrum (cosine representation) and one for the imaginary part (sine
representation).  Both use the same observed data and the same forward
operator; for a physical, causal spectrum the two reconstructions of the
time-domain response agree.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .forward import ForwardOperator
from .inversion import GNResult, difference_matrix, gauss_newton_multi

__all__ = ["BranchResult", "SpectrumResult", "extract_spectrum"]

_TINY = 1e-300


@dataclass
class BranchResult:
    """Result of one branch (real or imaginary part)."""

    part: str
    frequency: np.ndarray
    spectrum: np.ndarray
    predicted: tuple[np.ndarray, ...]
    relative_misfit: tuple[float, ...]
    log_rms: tuple[float, ...]
    solver: GNResult

    @property
    def rms(self) -> float:
        return self.solver.rms


@dataclass
class SpectrumResult:
    """Complex spectrum extracted from the data."""

    frequency: np.ndarray
    real: np.ndarray | None
    imag: np.ndarray | None
    reference: np.ndarray
    observed: tuple[np.ndarray, ...]
    branches: dict[str, BranchResult] = field(default_factory=dict)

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

    def predicted(self, part: str):
        return self.branches[part].predicted

    def summary(self) -> str:
        lines = [f"frequency: {self.frequency.size} points"]
        for part, branch in self.branches.items():
            lines.append(
                f"  {part:4s}: solver RMS={branch.solver.rms:.3f}, "
                f"mean relative misfit={np.mean(branch.relative_misfit):.3%}, "
                f"iterations={branch.solver.iterations}"
            )
        return "\n".join(lines)


def _one_part(
    operator: ForwardOperator,
    part: str,
    observed,
    weights,
    reference_part,
    *,
    lambda_factor: float,
    max_iter: int,
    rms_tol: float,
    obj_weights,
    rms_stop: str,
    mgda_norm: str,
    mgda_weight_mode: str,
    mo_solver: str,
    fliege_beta: float,
    verbose: bool,
) -> BranchResult:
    n_freq = operator.n_frequencies
    n_step = operator.n_steps
    p_ref = -np.asarray(reference_part, dtype=float)
    if np.any(p_ref <= 0):
        raise ValueError(
            f"reference {part} part must be negative (p_ref = -{part} > 0); "
            "check the sign convention of the reference spectrum"
        )
    x_ref = np.log(p_ref)
    x_init = x_ref * 1.01

    step_matrix = operator.step_matrix(part)
    g_ref = np.log((step_matrix @ p_ref) ** 2 + _TINY)

    y_list, fwd_list, jac_list = [], [], []
    for j, channel in enumerate(operator.channels):
        A = operator.matrix(channel, part)
        y = np.asarray(observed[j], dtype=float)
        if y.shape != channel.times.shape:
            raise ValueError(
                f"channel {channel.name}: data length {y.size} != "
                f"number of gates {channel.times.size}"
            )
        if np.any(y <= 0):
            raise ValueError(
                f"channel {channel.name}: log-domain inversion requires positive data"
            )

        ref_pred = A @ (-p_ref)
        if np.mean(np.sign(ref_pred) * np.sign(y)) < 0:
            raise ValueError(
                f"channel {channel.name}: observed data and reference response have "
                "opposite signs; multiply the data (and the reference) by -1"
            )

        y_list.append(np.log(y * y))
        fwd_list.append(lambda x, A=A: np.log((A @ np.exp(x)) ** 2 + _TINY))
        jac_list.append(
            lambda x, A=A: (2.0 / (A @ np.exp(x)))[:, None] * A * np.exp(x)[None, :]
        )

    def g_fwd(x):
        return np.log((step_matrix @ np.exp(x)) ** 2 + _TINY)

    def g_jac(x):
        p = np.exp(x)
        return (2.0 / (step_matrix @ p))[:, None] * step_matrix * p[None, :]

    dx_diff = difference_matrix(n_freq, 1)
    dg_diff = difference_matrix(n_step, 2)

    solver = gauss_newton_multi(
        y_list,
        weights,
        fwd_list,
        jac_list,
        g_ref,
        dg_diff,
        g_fwd,
        g_jac,
        x_init,
        x_ref,
        dx_diff,
        lambda_factor=lambda_factor,
        max_iter=max_iter,
        rms_tol=rms_tol,
        obj_weights=obj_weights,
        rms_stop=rms_stop,
        mgda_norm=mgda_norm,
        mgda_weight_mode=mgda_weight_mode,
        mo_solver=mo_solver,
        fliege_beta=fliege_beta,
        verbose=verbose,
    )

    p = np.exp(solver.x)
    spectrum = -p
    predicted, rel_misfit, log_rms = [], [], []
    for j, channel in enumerate(operator.channels):
        A = operator.matrix(channel, part)
        pred = -(A @ p)
        y = np.asarray(observed[j], dtype=float)
        predicted.append(pred)
        rel_misfit.append(float(np.sqrt(np.mean(((pred - y) / y) ** 2))))
        log_rms.append(float(np.sqrt(np.mean((np.log(pred * pred) - np.log(y * y)) ** 2))))

    return BranchResult(
        part=part,
        frequency=operator.frequencies,
        spectrum=spectrum,
        predicted=tuple(predicted),
        relative_misfit=tuple(rel_misfit),
        log_rms=tuple(log_rms),
        solver=solver,
    )


def extract_spectrum(
    operator: ForwardOperator,
    observed,
    reference: np.ndarray,
    *,
    relative_error=0.03,
    part: str = "both",
    lambda_factor: float = 1e3,
    max_iter: int = 1000,
    rms_tol: float = 1.0,
    obj_weights=None,
    rms_stop: str = "objective",
    mgda_norm: str = "raw",
    mgda_weight_mode: str = "alpha",
    mo_solver: str = "mgda",
    fliege_beta: float = 0.5,
    verbose: bool = True,
) -> SpectrumResult:
    """Extract the complex spectrum from waveform-convolved gate data.

    Parameters
    ----------
    operator : ForwardOperator
        Built by :func:`temspectrum.forward.build_operator`.
    observed : sequence[ndarray]
        One observed decay per channel, in the same order as
        ``operator.channels`` and on the same gate times.  Values must be
        positive and in the same sign convention as ``reference``.
    reference : ndarray
        Reference complex spectrum ``B_ref`` on ``operator.frequencies``.
        For a loop over a layered earth use
        :mod:`temspectrum.reference`; the reference sets the low-frequency
        behaviour and the sign convention of the result.
    relative_error : float or sequence
        Relative data uncertainty (scalar or one value/array per channel).
        The log-domain weight is ``1 / (2 * relative_error)``.
    part : {'both', 'real', 'imag'}
        Which part(s) of the spectrum to invert.
    lambda_factor, max_iter, rms_tol, obj_weights, rms_stop, mgda_norm,
    mgda_weight_mode, mo_solver, fliege_beta
        Passed to :func:`temspectrum.inversion.gauss_newton_multi`.

    Returns
    -------
    SpectrumResult
    """
    observed = tuple(np.asarray(y, dtype=float) for y in observed)
    if len(observed) != len(operator.channels):
        raise ValueError(
            f"got {len(observed)} datasets for {len(operator.channels)} channels"
        )
    reference = np.asarray(reference, dtype=complex)
    if reference.shape != operator.frequencies.shape:
        raise ValueError(
            f"reference has shape {reference.shape}, expected {operator.frequencies.shape}"
        )

    if isinstance(relative_error, (list, tuple)):
        rel = [np.asarray(r, dtype=float) for r in relative_error]
        if len(rel) != len(observed):
            raise ValueError("relative_error must be a scalar or one entry per channel")
        for j, r in enumerate(rel):
            if r.ndim == 0:
                rel[j] = np.full(observed[j].size, float(r))
            elif r.shape != observed[j].shape:
                raise ValueError(
                    f"relative_error[{j}] has shape {r.shape}, expected {observed[j].shape}"
                )
    else:
        rel = [np.full(y.size, float(relative_error)) for y in observed]
    for r in rel:
        if np.any(r <= 0) or np.any(~np.isfinite(r)):
            raise ValueError("relative_error must be positive and finite")

    weights = [1.0 / (2.0 * r) for r in rel]
    parts = ("real", "imag") if part == "both" else (part,)
    branches = {}
    for name in parts:
        if verbose:
            print(f"\n=== {name} part ===")
        branches[name] = _one_part(
            operator,
            name,
            observed,
            weights,
            reference.real if name == "real" else reference.imag,
            lambda_factor=lambda_factor,
            max_iter=max_iter,
            rms_tol=rms_tol,
            obj_weights=obj_weights,
            rms_stop=rms_stop,
            mgda_norm=mgda_norm,
            mgda_weight_mode=mgda_weight_mode,
            mo_solver=mo_solver,
            fliege_beta=fliege_beta,
            verbose=verbose,
        )

    return SpectrumResult(
        frequency=operator.frequencies,
        real=branches["real"].spectrum if "real" in branches else None,
        imag=branches["imag"].spectrum if "imag" in branches else None,
        reference=reference,
        observed=observed,
        branches=branches,
    )
