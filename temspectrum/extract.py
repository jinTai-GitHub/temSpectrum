# -*- coding: utf-8 -*-
"""Extraction of the complex frequency response and its uncertainty.

Two independent log-domain inversions are run: one for the real part of
the spectrum (cosine representation) and one for the imaginary part (sine
representation).  Both use the same observed data and the same forward
operator; for a physical, causal spectrum the two reconstructions of the
time-domain response agree.

Uncertainty
-----------
The Gauss-Newton solver returns the inverse Hessian in the log-spectrum
space, ``C_x``.  With ``p = -B_part = exp(x)`` the delta method gives

    C_B = diag(p) C_x diag(p),
    sigma_B = sqrt(diag(C_B)),

the posterior (regularised) standard deviation of the spectrum part.  It is
stored on every :class:`BranchResult` and propagated to ``|B|`` in
:class:`SpectrumResult`.

Gates with non-finite / non-positive data or errors are ignored, so a
station with missing gates can be passed directly (NaNs are allowed).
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
    std: np.ndarray
    predicted: tuple[np.ndarray, ...]
    relative_misfit: tuple[float, ...]
    log_rms: tuple[float, ...]
    valid: tuple[np.ndarray, ...]
    solver: GNResult

    @property
    def rms(self) -> float:
        return self.solver.rms

    @property
    def relative_std(self) -> np.ndarray:
        return self.std / np.maximum(np.abs(self.spectrum), _TINY)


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
    def std_real(self) -> np.ndarray | None:
        branch = self.branches.get("real")
        return None if branch is None else branch.std

    @property
    def std_imag(self) -> np.ndarray | None:
        branch = self.branches.get("imag")
        return None if branch is None else branch.std

    @property
    def amplitude(self) -> np.ndarray:
        return np.abs(self.complex)

    @property
    def amplitude_std(self) -> np.ndarray:
        """First-order uncertainty of ``|B|`` from the real/imag variances."""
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
                f"mean relative misfit={np.nanmean(branch.relative_misfit):.3%}, "
                f"median rel. std (all f)={np.median(branch.relative_std):.3%}, "
                f"iterations={branch.solver.iterations}"
            )
        return "\n".join(lines)


def _subset_obj_weights(obj_weights, full_indices, n_full):
    """Map user weights given for all channels to the active channels."""
    if obj_weights is None:
        return None
    if np.ndim(obj_weights) == 0:
        idx = int(obj_weights)
        if idx not in full_indices:
            raise ValueError(
                f"obj_weights selects channel {idx}, but that channel has no valid gates"
            )
        return full_indices.index(idx)
    w = np.asarray(obj_weights, dtype=float).ravel()
    if w.size != n_full:
        raise ValueError(
            f"obj_weights has length {w.size}, expected {n_full} (one per channel)"
        )
    active = np.array([w[i] for i in full_indices], dtype=float)
    if active.sum() <= 0:
        raise ValueError("the active channels have zero total obj_weights")
    return active


def _one_part(
    operator: ForwardOperator,
    part: str,
    observed,
    relative_errors,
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

    entries = []
    y_list, fwd_list, jac_list, weight_list = [], [], [], []
    for j, channel in enumerate(operator.channels):
        A_full = operator.matrix(channel, part)
        y_full = np.asarray(observed[j], dtype=float)
        rel_full = np.asarray(relative_errors[j], dtype=float)
        if y_full.shape != channel.times.shape:
            raise ValueError(
                f"channel {channel.name}: data length {y_full.size} != "
                f"number of gates {channel.times.size}"
            )
        valid = (
            np.isfinite(y_full)
            & (y_full > 0)
            & np.isfinite(rel_full)
            & (rel_full > 0)
        )
        if np.count_nonzero(valid) < 2:
            if verbose:
                print(f"  channel {channel.name}: fewer than 2 valid gates, skipped")
            continue

        A = A_full[valid]
        y = y_full[valid]
        w = 1.0 / (2.0 * rel_full[valid])
        ref_pred = A @ (-p_ref)
        if np.mean(np.sign(ref_pred) * np.sign(y)) < 0:
            raise ValueError(
                f"channel {channel.name}: observed data and reference response have "
                "opposite signs; multiply the data (and the reference) by -1"
            )
        entries.append({"full_index": j, "valid": valid, "A": A, "y": y})
        y_list.append(np.log(y * y))
        weight_list.append(w)
        fwd_list.append(lambda x, A=A: np.log((A @ np.exp(x)) ** 2 + _TINY))
        jac_list.append(
            lambda x, A=A: (2.0 / (A @ np.exp(x)))[:, None] * A * np.exp(x)[None, :]
        )

    if not entries:
        raise ValueError("no channel has at least two valid gates")

    def g_fwd(x):
        return np.log((step_matrix @ np.exp(x)) ** 2 + _TINY)

    def g_jac(x):
        p = np.exp(x)
        return (2.0 / (step_matrix @ p))[:, None] * step_matrix * p[None, :]

    dx_diff = difference_matrix(n_freq, 1)
    dg_diff = difference_matrix(n_step, 2)
    active_indices = [entry["full_index"] for entry in entries]
    obj_weights_active = _subset_obj_weights(
        obj_weights, active_indices, len(operator.channels)
    )

    solver = gauss_newton_multi(
        y_list,
        weight_list,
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
        obj_weights=obj_weights_active,
        rms_stop=rms_stop,
        mgda_norm=mgda_norm,
        mgda_weight_mode=mgda_weight_mode,
        mo_solver=mo_solver,
        fliege_beta=fliege_beta,
        verbose=verbose,
    )

    p = np.exp(solver.x)
    spectrum = -p
    # delta method: diag(C_B) = p**2 * diag(C_x)
    var_b = p * p * np.diag(solver.covariance)
    std = np.sqrt(np.maximum(var_b, 0.0))

    predicted, rel_misfit, log_rms, valid_masks = [], [], [], []
    by_index = {entry["full_index"]: entry for entry in entries}
    for j, channel in enumerate(operator.channels):
        full = np.full(channel.n_gates, np.nan, dtype=float)
        valid = np.isfinite(np.asarray(observed[j], dtype=float))
        entry = by_index.get(j)
        if entry is not None:
            valid = entry["valid"]
            pred = -(entry["A"] @ p)
            full[valid] = pred
            y = entry["y"]
            rel_misfit.append(float(np.sqrt(np.mean(((pred - y) / y) ** 2))))
            log_rms.append(
                float(np.sqrt(np.mean((np.log(pred * pred) - np.log(y * y)) ** 2)))
            )
        else:
            rel_misfit.append(float("nan"))
            log_rms.append(float("nan"))
        predicted.append(full)
        valid_masks.append(valid)

    return BranchResult(
        part=part,
        frequency=operator.frequencies,
        spectrum=spectrum,
        std=std,
        predicted=tuple(predicted),
        relative_misfit=tuple(rel_misfit),
        log_rms=tuple(log_rms),
        valid=tuple(valid_masks),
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
    """Extract the complex spectrum and its standard deviation.

    Parameters
    ----------
    operator : ForwardOperator
        Built by :func:`temspectrum.forward.build_operator`.
    observed : sequence[ndarray]
        One observed decay per channel, in the same order as
        ``operator.channels`` and on the same gate times.  Non-finite or
        non-positive gates are ignored (NaNs are allowed).
    reference : ndarray
        Reference complex spectrum ``B_ref`` on ``operator.frequencies``.
        The reference sets the low-frequency behaviour and the sign
        convention of the result.
    relative_error : float or sequence
        Relative data uncertainty (scalar or one value/array per channel).
        The log-domain weight is ``1 / (2 * relative_error)``.  Gates with
        non-finite or non-positive errors are ignored.
    part : {'both', 'real', 'imag'}
        Which part(s) of the spectrum to invert.
    lambda_factor, max_iter, rms_tol, obj_weights, rms_stop, mgda_norm,
    mgda_weight_mode, mo_solver, fliege_beta
        Passed to :func:`temspectrum.inversion.gauss_newton_multi`.

    Returns
    -------
    SpectrumResult
        ``branches[part].spectrum`` is the spectrum part (T/A),
        ``branches[part].std`` its posterior standard deviation, and
        ``branches[part].predicted`` the reconstructed decay (NaN at
        ignored gates).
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
    if part not in ("both", "real", "imag"):
        raise ValueError("part must be 'both', 'real' or 'imag'")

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

    parts = ("real", "imag") if part == "both" else (part,)
    branches = {}
    for name in parts:
        if verbose:
            print(f"\n=== {name} part ===")
        branches[name] = _one_part(
            operator,
            name,
            observed,
            rel,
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
